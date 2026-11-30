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

package functiontool

import (
	"fmt"
	"maps"
	"reflect"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
)

// prepareArgs drops the arguments s does not declare (see dropUndeclared) and
// lists the mandatory ones that are missing (see missingMandatory). A nil map
// is returned unchanged, so the validator still refuses a JSON null.
func prepareArgs(s *jsonschema.Schema, args map[string]any) (map[string]any, []string) {
	if args == nil {
		return nil, nil
	}
	args = dropUndeclared(s, args)
	return args, missingMandatory(s, args)
}

// dropUndeclared returns args without the keys s does not declare, when s
// forbids extra properties, as the schema jsonschema-go infers for every
// struct does. A model may send an argument the function does not take, and
// the call then runs with the arguments it does take. A schema that allows
// extra properties, such as a map's, keeps every key, because its handler
// asked for them. args is not modified; a copy is returned when a key is
// dropped.
func dropUndeclared(s *jsonschema.Schema, args map[string]any) map[string]any {
	if s == nil || !isFalseSchema(s.AdditionalProperties) {
		return args
	}
	var out map[string]any
	for k := range args {
		if _, ok := s.Properties[k]; ok {
			continue
		}
		if out == nil {
			out = maps.Clone(args)
		}
		delete(out, k)
	}
	if out == nil {
		return args
	}
	return out
}

// isFalseSchema reports whether s is the schema that matches nothing, which
// jsonschema-go writes as {"not": {}}. It is what jsonschema-go infers as the
// additionalProperties of every struct.
func isFalseSchema(s *jsonschema.Schema) bool {
	return s != nil && reflect.DeepEqual(*s, jsonschema.Schema{Not: &jsonschema.Schema{}})
}

// missingMandatory returns the names in s's required list, in that list's
// order, that args does not hold. For an inferred struct schema that is field
// order, and a field with omitempty or omitzero is not mandatory.
func missingMandatory(s *jsonschema.Schema, args map[string]any) []string {
	if s == nil {
		return nil
	}
	var missing []string
	for _, name := range s.Required {
		if _, ok := args[name]; !ok {
			missing = append(missing, name)
		}
	}
	return missing
}

// missingArgsText is the answer to a call without all mandatory arguments.
// The model reads it and can call the tool again with every argument.
func missingArgsText(toolName string, missing []string) string {
	return fmt.Sprintf("Invoking `%s()` failed as the following mandatory input parameters are not present:\n%s\n"+
		"You could retry calling this tool, but it is IMPORTANT for you to provide all the mandatory parameters.",
		toolName, strings.Join(missing, "\n"))
}

// schemaOf returns the schema r resolved, or nil for a nil r.
func schemaOf(r *jsonschema.Resolved) *jsonschema.Schema {
	if r == nil {
		return nil
	}
	return r.Schema()
}
