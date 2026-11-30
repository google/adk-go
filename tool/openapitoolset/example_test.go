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

package openapitoolset_test

import (
	"fmt"
	"log"
	"slices"

	"google.golang.org/adk/v2/tool/openapitoolset"
)

func ExampleNewTool() {
	t, err := openapitoolset.NewTool(openapitoolset.ToolConfig{
		Name:        "create_order",
		Description: "Creates an order.",
		Endpoint:    openapitoolset.Endpoint{BaseURL: "https://shop.example", Path: "/stores/{storeId}/orders", Method: "post"},
		Operation: map[string]any{
			"parameters": []any{
				map[string]any{"name": "storeId", "in": "path", "required": true, "schema": map[string]any{"type": "string"}},
			},
			"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{
				"schema": map[string]any{
					"type":       "object",
					"required":   []any{"item"},
					"properties": map[string]any{"item": map[string]any{"type": "string"}, "quantity": map[string]any{"type": "integer"}},
				},
			}}},
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	schema := t.Declaration().ParametersJsonSchema.(map[string]any)
	var names []string
	for name := range schema["properties"].(map[string]any) {
		names = append(names, name)
	}
	slices.Sort(names)
	fmt.Println(names)
	fmt.Println(schema["required"])
	// Output:
	// [item quantity store_id]
	// [store_id item]
}
