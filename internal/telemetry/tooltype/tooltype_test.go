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

package tooltype_test

import (
	"testing"

	"google.golang.org/adk/v2/internal/telemetry/tooltype"
)

type stubReporter struct {
	typ tooltype.Type
}

func (s stubReporter) GenAIToolType() tooltype.Type { return s.typ }

func TestResolve(t *testing.T) {
	tests := []struct {
		name string
		tool any
		want tooltype.Type
	}{
		{name: "nil", tool: nil, want: ""},
		{name: "non-reporter", tool: struct{}{}, want: ""},
		{name: "function", tool: stubReporter{tooltype.Function}, want: tooltype.Function},
		{name: "extension", tool: stubReporter{tooltype.Extension}, want: tooltype.Extension},
		{name: "datastore", tool: stubReporter{tooltype.Datastore}, want: tooltype.Datastore},
		{name: "empty reporter", tool: stubReporter{}, want: ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := tooltype.Resolve(tc.tool); got != tc.want {
				t.Errorf("Resolve(%T) = %q, want %q", tc.tool, got, tc.want)
			}
		})
	}
}
