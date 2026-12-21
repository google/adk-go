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
	"encoding/json"
	"fmt"
	"log"
	"slices"

	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/openapitoolset"
)

func ExampleNew() {
	spec := `
openapi: 3.0.0
servers:
  - url: https://pets.example
paths:
  /pets:
    get:
      operationId: listPets
      summary: Lists pets.
    post:
      operationId: createPet
  /pets/{petId}:
    get:
      summary: Gets one pet.
`
	ts, err := openapitoolset.New(openapitoolset.Config{SpecText: spec, SpecType: openapitoolset.SpecTypeYAML})
	if err != nil {
		log.Fatal(err)
	}
	tools, err := ts.Tools(nil)
	if err != nil {
		log.Fatal(err)
	}
	for _, t := range tools {
		fmt.Println(t.Name())
	}
	// Output:
	// list_pets
	// create_pet
	// pets_pet_id_get
}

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

// A prefix keeps the names of two APIs apart in one agent, and a filter
// offers the model only some of the operations. The filter sees the names
// without the prefix, and Tool finds every operation by its unprefixed name.
func ExampleNew_toolNamePrefix() {
	spec := `
openapi: 3.0.0
servers:
  - url: https://pets.example
paths:
  /pets:
    get:
      operationId: listPets
    post:
      operationId: createPet
  /pets/{petId}:
    delete:
      operationId: deletePet
`
	ts, err := openapitoolset.New(openapitoolset.Config{
		SpecText:       spec,
		SpecType:       openapitoolset.SpecTypeYAML,
		ToolNamePrefix: "petstore",
		ToolFilter:     tool.StringPredicate([]string{"list_pets", "create_pet"}),
	})
	if err != nil {
		log.Fatal(err)
	}
	tools, err := ts.Tools(nil)
	if err != nil {
		log.Fatal(err)
	}
	for _, t := range tools {
		fmt.Println(t.Name(), t.(*openapitoolset.RESTAPITool).Declaration().Name)
	}
	_, found := ts.Tool("delete_pet")
	fmt.Println("delete_pet:", found)
	_, found = ts.Tool("petstore_list_pets")
	fmt.Println("petstore_list_pets:", found)
	// Output:
	// petstore_list_pets petstore_list_pets
	// petstore_create_pet petstore_create_pet
	// delete_pet: true
	// petstore_list_pets: false
}

// Operation returns the operation the tool calls, with every $ref of the
// specification resolved, the path's parameters merged into its parameters,
// and null values removed. Endpoint returns where it sends the request.
func ExampleRESTAPITool_Operation() {
	spec := `
openapi: 3.0.0
servers:
  - url: https://pets.example/v1
paths:
  /pets:
    post:
      operationId: createPet
      summary: Creates a pet.
      deprecated: null
      requestBody:
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/Pet'
components:
  schemas:
    Pet:
      type: object
      required: [name]
      properties:
        name: {type: string}
`
	ts, err := openapitoolset.New(openapitoolset.Config{SpecText: spec, SpecType: openapitoolset.SpecTypeYAML})
	if err != nil {
		log.Fatal(err)
	}
	pet, _ := ts.Tool("create_pet")
	fmt.Printf("%+v\n", pet.Endpoint())
	b, err := json.MarshalIndent(pet.Operation(), "", "  ")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(string(b))
	// Output:
	// {BaseURL:https://pets.example/v1 Path:/pets Method:post}
	// {
	//   "operationId": "createPet",
	//   "parameters": [],
	//   "requestBody": {
	//     "content": {
	//       "application/json": {
	//         "schema": {
	//           "properties": {
	//             "name": {
	//               "type": "string"
	//             }
	//           },
	//           "required": [
	//             "name"
	//           ],
	//           "type": "object"
	//         }
	//       }
	//     }
	//   },
	//   "summary": "Creates a pet."
	// }
}

// Colliding tool names (such as getItem and get_item) are disambiguated in
// spec order with numeric suffixes within 60 runes before ToolFilter and
// ToolNamePrefix are applied.
func ExampleNew_disambiguateToolNames() {
	spec := `
openapi: 3.0.0
servers:
  - url: https://shop.example
paths:
  /v1/items:
    get:
      operationId: getItem
  /v2/items:
    get:
      operationId: get_item
`
	ts, err := openapitoolset.New(openapitoolset.Config{SpecText: spec, SpecType: openapitoolset.SpecTypeYAML})
	if err != nil {
		log.Fatal(err)
	}
	tools, err := ts.Tools(nil)
	if err != nil {
		log.Fatal(err)
	}
	for _, t := range tools {
		fmt.Println(t.Name())
	}
	// Output:
	// get_item
	// get_item_2
}
