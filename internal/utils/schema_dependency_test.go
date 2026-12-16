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

package utils

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/jsonschema-go/jsonschema"
)

func TestCanonicalize_DependencyPropertyOrder(t *testing.T) {
	for _, keyword := range []string{"dependencies", "dependentRequired"} {
		t.Run(keyword, func(t *testing.T) {
			first := map[string]any{keyword: map[string]any{
				"credit_card": []any{"billing_address", "name"},
			}}
			second := map[string]any{keyword: map[string]any{
				"credit_card": []any{"name", "billing_address"},
			}}
			gotFirst, err := canonicalize(first)
			if err != nil {
				t.Fatalf("canonicalize(first) failed: %v", err)
			}
			gotSecond, err := canonicalize(second)
			if err != nil {
				t.Fatalf("canonicalize(second) failed: %v", err)
			}
			if diff := cmp.Diff(string(gotFirst), string(gotSecond)); diff != "" {
				t.Errorf("canonicalize() mismatch for reordered dependency properties (-want +got):\n%s", diff)
			}
		})
	}
}

func TestCanonicalSchemaJSON_DependentRequiredOrder(t *testing.T) {
	first := &jsonschema.Schema{
		Type: "object",
		DependentRequired: map[string][]string{
			"credit_card": {"billing_address", "name"},
		},
	}
	second := &jsonschema.Schema{
		Type: "object",
		DependentRequired: map[string][]string{
			"credit_card": {"name", "billing_address"},
		},
	}

	gotFirst, err := CanonicalSchemaJSON(first)
	if err != nil {
		t.Fatalf("CanonicalSchemaJSON(first) failed: %v", err)
	}
	gotSecond, err := CanonicalSchemaJSON(second)
	if err != nil {
		t.Fatalf("CanonicalSchemaJSON(second) failed: %v", err)
	}
	if diff := cmp.Diff(string(gotFirst), string(gotSecond)); diff != "" {
		t.Errorf("CanonicalSchemaJSON() mismatch for reordered dependentRequired (-want +got):\n%s", diff)
	}
}
