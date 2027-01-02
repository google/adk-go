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

package workflow

import (
	"errors"
	"iter"
	"strconv"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/google/jsonschema-go/jsonschema"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/workflowroute"
	"google.golang.org/adk/v2/session"
)

func TestUniqueNames(t *testing.T) {
	type nodeSetup struct{ aName, bName, cName string }
	tests := []struct {
		name           string
		setup          nodeSetup
		expectErrorMsg string
	}{
		{
			name:  "unique names",
			setup: nodeSetup{"A", "B", "C"},
		},
		{
			name:           "duplicate node names in From",
			setup:          nodeSetup{"A", "A", "C"},
			expectErrorMsg: "duplicate node name: A",
		},
		{
			name:           "duplicate node names in To",
			setup:          nodeSetup{"A", "B", "A"},
			expectErrorMsg: "duplicate node name: A",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			nodeA := newDummyNode(tc.setup.aName)
			nodeB := newDummyNode(tc.setup.bName)
			nodeC := newDummyNode(tc.setup.cName)
			edges := []Edge{
				{From: nodeA, To: nodeB},
				{From: nodeB, To: nodeC},
			}
			err := validateUniqueNames(edges)
			if tc.expectErrorMsg != "" {
				if err == nil {
					t.Errorf("expected error matching %q, got none", tc.expectErrorMsg)
				} else if !strings.Contains(err.Error(), tc.expectErrorMsg) {
					t.Errorf("expected error containing %q, got %v", tc.expectErrorMsg, err)
				}
			} else if err != nil {
				t.Errorf("expected no error, got %v", err)
			}
		})
	}
}

func TestStartNodePresent(t *testing.T) {
	tests := []struct {
		name           string
		edges          []Edge
		expectErrorMsg string
	}{
		{
			name: "with start node",
			edges: func() []Edge {
				nodeA := newDummyNode("A")
				nodeB := newDummyNode("B")
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
				}
			}(),
		},
		{
			name: "no start node",
			edges: func() []Edge {
				nodeA := newDummyNode("A")
				nodeB := newDummyNode("B")
				return []Edge{
					{From: nodeA, To: nodeB},
				}
			}(),
			expectErrorMsg: "no start node found",
		},
		{
			name:  "empty edges",
			edges: []Edge{},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateStartNodePresent(tc.edges)
			if tc.expectErrorMsg != "" {
				if err == nil {
					t.Errorf("expected error matching %q, got none", tc.expectErrorMsg)
				} else if !strings.Contains(err.Error(), tc.expectErrorMsg) {
					t.Errorf("expected error containing %q, got %v", tc.expectErrorMsg, err)
				}
			} else if err != nil {
				t.Errorf("expected no error, got %v", err)
			}
		})
	}
}

func TestStartNodeNoIncomingEdges(t *testing.T) {
	tests := []struct {
		name           string
		edges          []Edge
		expectErrorMsg string
	}{
		{
			name: "start node with no incoming edges",
			edges: func() []Edge {
				nodeA := newDummyNode("A")
				nodeB := newDummyNode("B")
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
				}
			}(),
		},
		{
			name: "start node has incoming edges",
			edges: func() []Edge {
				nodeA := newDummyNode("A")
				nodeB := newDummyNode("B")
				return []Edge{
					{From: nodeA, To: Start},
					{From: Start, To: nodeB},
				}
			}(),
			expectErrorMsg: "node points to start node: A",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateStartNodeNoIncoming(tc.edges)
			if tc.expectErrorMsg != "" {
				if err == nil {
					t.Errorf("expected error matching %q, got none", tc.expectErrorMsg)
				} else if !strings.Contains(err.Error(), tc.expectErrorMsg) {
					t.Errorf("expected error containing %q, got %v", tc.expectErrorMsg, err)
				}
			}
		})
	}
}

func TestDuplicateEdges(t *testing.T) {
	nodeA := newDummyNode("A")
	nodeB := newDummyNode("B")
	tests := []struct {
		name      string
		edges     []Edge
		expectErr bool
	}{
		{
			name:  "no duplicate edges",
			edges: []Edge{{From: nodeA, To: nodeB}},
		},
		{
			name:      "duplicate edges",
			edges:     []Edge{{From: nodeA, To: nodeB}, {From: nodeA, To: nodeB}},
			expectErr: true,
		},
		{
			name:      "duplicate edges with different routes",
			edges:     []Edge{{From: nodeA, To: nodeB, Route: StringRoute("test1")}, {From: nodeA, To: nodeB, Route: StringRoute("test2")}},
			expectErr: true,
		},
		{
			name:      "duplicate edges one without route",
			edges:     []Edge{{From: nodeA, To: nodeB, Route: StringRoute("test1")}, {From: nodeA, To: nodeB}},
			expectErr: true,
		},
		{
			name:  "empty edges",
			edges: []Edge{},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if err := validateUniqueEdges(newGraph(tc.edges)); err != nil && !tc.expectErr {
				t.Errorf("got an error %v, expected none", err)
			} else if err == nil && tc.expectErr {
				t.Errorf("expected an error, got none")
			}
		})
	}
}

func TestDefaultRoute(t *testing.T) {
	nodeA := newDummyNode("A")
	nodeB := newDummyNode("B")
	nodeC := newDummyNode("C")
	tests := []struct {
		name      string
		edges     []Edge
		expectErr error
	}{
		{
			name:  "single default route",
			edges: []Edge{{From: nodeA, To: nodeB, Route: Default}},
		},
		{
			name:      "multiple default routes",
			edges:     []Edge{{From: nodeA, To: nodeB, Route: Default}, {From: nodeA, To: nodeC, Route: Default}},
			expectErr: ErrMultipleDefaultRoutes,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if err := validateDefaultRoute(newGraph(tc.edges)); !errors.Is(err, tc.expectErr) {
				t.Errorf("got %v, expected %v", err, tc.expectErr)
			}
		})
	}
}

func TestConnectivity(t *testing.T) {
	nodeA := newDummyNode("A")
	nodeB := newDummyNode("B")
	nodeC := newDummyNode("C")
	tests := []struct {
		name           string
		edges          []Edge
		expectErrorMsg string
	}{
		{
			name: "all nodes connected",
			edges: []Edge{
				{From: Start, To: nodeA},
				{From: nodeA, To: nodeB},
				{From: nodeB, To: nodeC},
			},
		},
		{
			name: "disconnected nodes",
			edges: []Edge{
				{From: Start, To: nodeA},
				{From: nodeB, To: nodeC},
			},
			expectErrorMsg: "nodes not reachable from start node: \"B, C\"",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateConnectivity(newGraph(tc.edges))
			if tc.expectErrorMsg != "" {
				if err == nil {
					t.Errorf("expected error matching %q, got none", tc.expectErrorMsg)
				} else if !strings.Contains(err.Error(), tc.expectErrorMsg) {
					t.Errorf("expected error containing %q, got %v", tc.expectErrorMsg, err)
				}
			} else if err != nil {
				t.Errorf("expected no error, got %v", err)
			}
		})
	}
}

func TestValidateCycles(t *testing.T) {
	tests := []struct {
		name      string
		edges     func() []Edge
		expectErr bool
	}{
		{
			name: "no cycles",
			edges: func() []Edge {
				nodeA := newDummyNode("A")
				nodeB := newDummyNode("B")
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
				}
			},
			expectErr: false,
		},
		{
			name: "no cycles diamond graph",
			edges: func() []Edge {
				nodeA := newDummyNode("A")
				nodeB := newDummyNode("B")
				nodeC := newDummyNode("C")
				nodeD := newDummyNode("D")
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
					{From: nodeA, To: nodeC},
					{From: nodeB, To: nodeD},
					{From: nodeC, To: nodeD},
				}
			},
			expectErr: false,
		},
		{
			name: "only conditional cycle",
			edges: func() []Edge {
				nodeA := newDummyNode("A")
				nodeB := newDummyNode("B")
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
					{From: nodeB, To: nodeA, Route: StringRoute("back")},
				}
			},
			expectErr: false,
		},
		{
			name: "both conditional and unconditional cycles",
			edges: func() []Edge {
				nodeA := newDummyNode("A")
				nodeB := newDummyNode("B")
				nodeC := newDummyNode("C")
				nodeD := newDummyNode("D")
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
					{From: nodeB, To: nodeA, Route: StringRoute("back")},
					{From: Start, To: nodeC},
					{From: nodeC, To: nodeD},
					{From: nodeD, To: nodeC}, // Unconditional
				}
			},
			expectErr: true,
		},
		{
			name: "cycle with default route",
			edges: func() []Edge {
				nodeA := newDummyNode("A")
				nodeB := newDummyNode("B")
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
					{From: nodeB, To: nodeA, Route: Default},
				}
			},
			expectErr: false,
		},
		{
			name:      "empty graph",
			edges:     func() []Edge { return []Edge{} },
			expectErr: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateCycles(newGraph(tc.edges()))
			if tc.expectErr && err == nil {
				t.Errorf("expected error, got none")
			} else if !tc.expectErr && err != nil {
				t.Errorf("expected no error, got %v", err)
			}
		})
	}
}

func TestValidateFanIn(t *testing.T) {
	tests := []struct {
		name      string
		edges     func() []Edge
		expectErr bool
	}{
		{
			name: "non-Join diamond fan-in rejected",
			edges: func() []Edge {
				a, b, c, d := newDummyNode("A"), newDummyNode("B"), newDummyNode("C"), newDummyNode("D")
				return []Edge{
					{From: Start, To: a},
					{From: a, To: b},
					{From: a, To: c},
					{From: b, To: d},
					{From: c, To: d},
				}
			},
			expectErr: true,
		},
		{
			name: "JoinNode diamond fan-in allowed",
			edges: func() []Edge {
				a, b, c := newDummyNode("A"), newDummyNode("B"), newDummyNode("C")
				j := NewJoinNode("J")
				return []Edge{
					{From: Start, To: a},
					{From: a, To: b},
					{From: a, To: c},
					{From: b, To: j},
					{From: c, To: j},
				}
			},
			expectErr: false,
		},
		{
			name: "conditional loop-back not rejected",
			edges: func() []Edge {
				a, b := newDummyNode("A"), newDummyNode("B")
				// A has two incoming edges (Start + back-edge from B), but
				// the back-edge is conditional, so they don't fire together.
				return []Edge{
					{From: Start, To: a},
					{From: a, To: b},
					{From: b, To: a, Route: StringRoute("retry")},
				}
			},
			expectErr: false,
		},
		{
			name: "conditional fan-in not rejected",
			edges: func() []Edge {
				a, b, c, d := newDummyNode("A"), newDummyNode("B"), newDummyNode("C"), newDummyNode("D")
				// Only one of B/C routes into D at a time.
				return []Edge{
					{From: Start, To: a},
					{From: a, To: b},
					{From: a, To: c},
					{From: b, To: d, Route: StringRoute("x")},
					{From: c, To: d, Route: StringRoute("y")},
				}
			},
			expectErr: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateFanIn(newGraph(tc.edges()))
			if tc.expectErr && !errors.Is(err, ErrUnsupportedFanIn) {
				t.Errorf("got %v, want ErrUnsupportedFanIn", err)
			} else if !tc.expectErr && err != nil {
				t.Errorf("expected no error, got %v", err)
			}
		})
	}
}

// TestNew_NonJoinFanIn_Rejected confirms the fan-in check is wired into
// the public New constructor.
func TestNew_NonJoinFanIn_Rejected(t *testing.T) {
	a, b, c, d := newDummyNode("A"), newDummyNode("B"), newDummyNode("C"), newDummyNode("D")
	_, err := New("wf", []Edge{
		{From: Start, To: a},
		{From: a, To: b},
		{From: a, To: c},
		{From: b, To: d},
		{From: c, To: d},
	})
	if !errors.Is(err, ErrUnsupportedFanIn) {
		t.Errorf("New() error = %v, want ErrUnsupportedFanIn", err)
	}
}

func TestValidateSubWorkflowNames(t *testing.T) {
	// Create a valid sub-workflow
	subWf, err := New("inner_wf", []Edge{{From: Start, To: newDummyNode("A")}})
	if err != nil {
		t.Fatalf("failed to create sub-workflow: %v", err)
	}

	wfNode := &WorkflowNode{
		BaseNode:    NewBaseNode("nested_node", "", NodeConfig{}),
		subWorkflow: subWf,
	}

	tests := []struct {
		name           string
		parentName     string
		edges          []Edge
		expectErrorMsg string
	}{
		{
			name:       "no collision",
			parentName: "outer_wf",
			edges:      []Edge{{From: Start, To: wfNode}},
		},
		{
			name:           "collision with sub-workflow name",
			parentName:     "inner_wf",
			edges:          []Edge{{From: Start, To: wfNode}},
			expectErrorMsg: `sub-workflow name collision: "inner_wf"`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateSubWorkflowNames(tc.parentName, tc.edges)
			if tc.expectErrorMsg != "" {
				if err == nil {
					t.Errorf("expected error matching %q, got none", tc.expectErrorMsg)
				} else if !strings.Contains(err.Error(), tc.expectErrorMsg) {
					t.Errorf("expected error containing %q, got %v", tc.expectErrorMsg, err)
				}
			} else if err != nil {
				t.Errorf("expected no error, got %v", err)
			}
		})
	}
}

func TestDefaultValidateInput(t *testing.T) {
	// Set up schemas
	intSchema, err := (&jsonschema.Schema{Type: "integer"}).Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve integer schema: %v", err)
	}

	enumSchema, err := (&jsonschema.Schema{
		Type: "string",
		Enum: []any{"yes", "no"},
	}).Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve enum schema: %v", err)
	}

	structSchemaRaw, err := jsonschema.For[testValidationStruct](nil)
	if err != nil {
		t.Fatalf("failed to generate struct schema: %v", err)
	}
	structSchema, err := structSchemaRaw.Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve struct schema: %v", err)
	}

	stringSchema, err := (&jsonschema.Schema{Type: "string"}).Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve string schema: %v", err)
	}

	tests := []struct {
		name          string
		data          any
		schema        *jsonschema.Resolved
		want          any
		wantErrSubstr string
	}{
		{
			name:   "nil schema returns data as-is",
			data:   "hello",
			schema: nil,
			want:   "hello",
		},
		{
			name:   "nil data returns nil",
			data:   nil,
			schema: intSchema,
			want:   nil,
		},
		{
			name:   "string integer parsed as JSON integer",
			data:   "123",
			schema: intSchema,
			want:   float64(123), // JSON numbers unmarshal as float64 in any
		},
		{
			name:   "string matching enum element (raw fallback)",
			data:   "yes",
			schema: enumSchema,
			want:   "yes",
		},
		{
			name:          "plain text string failing integer schema",
			data:          "plain text",
			schema:        intSchema,
			wantErrSubstr: "loading",
		},
		{
			name: "map coerced to struct type via standard schema validation/conversion",
			data: map[string]any{
				"x": 42,
				"y": "hello",
			},
			schema: structSchema,
			want: map[string]any{
				"x": float64(42),
				"y": "hello",
			},
		},
		{
			name:   "string matching string schema does not attempt JSON parse",
			data:   "hello",
			schema: stringSchema,
			want:   "hello",
		},
		{
			name:          "valid JSON object missing required field",
			data:          `{"x":1}`,
			schema:        structSchema,
			wantErrSubstr: "missing properties",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := defaultValidateInput(tt.data, tt.schema)
			if tt.wantErrSubstr != "" {
				if err == nil {
					t.Fatalf("expected error containing %q, got nil", tt.wantErrSubstr)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			if diff := cmp.Diff(tt.want, got, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("defaultValidateInput() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

type testValidationStruct struct {
	X int    `json:"x"`
	Y string `json:"y"`
}

func TestSchemaIsString(t *testing.T) {
	tests := []struct {
		name   string
		schema *jsonschema.Schema
		want   bool
	}{
		{
			name:   "nil schema",
			schema: nil,
			want:   false,
		},
		{
			name: "type string",
			schema: &jsonschema.Schema{
				Type: "string",
			},
			want: true,
		},
		{
			name: "type integer",
			schema: &jsonschema.Schema{
				Type: "integer",
			},
			want: false,
		},
		{
			name: "types with string",
			schema: &jsonschema.Schema{
				Types: []string{"integer", "string"},
			},
			want: true,
		},
		{
			name: "types without string",
			schema: &jsonschema.Schema{
				Types: []string{"integer", "boolean"},
			},
			want: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var resolved *jsonschema.Resolved
			if tt.schema != nil {
				var err error
				resolved, err = tt.schema.Resolve(nil)
				if err != nil {
					t.Fatalf("failed to resolve schema: %v", err)
				}
			}
			got := schemaIsString(resolved)
			if got != tt.want {
				t.Errorf("schemaIsString() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestStaticSchemaValidation(t *testing.T) {
	type schemaTypeA struct {
		X int    `json:"x"`
		Y string `json:"y"`
	}
	type schemaTypeB struct {
		Val string `json:"val"`
	}

	schemaA, err := jsonschema.For[schemaTypeA](nil)
	if err != nil {
		t.Fatalf("failed to create schemaA: %v", err)
	}
	schemaAResolved, err := schemaA.Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve schemaA: %v", err)
	}

	schemaB, err := jsonschema.For[schemaTypeB](nil)
	if err != nil {
		t.Fatalf("failed to create schemaB: %v", err)
	}
	schemaBResolved, err := schemaB.Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve schemaB: %v", err)
	}

	// Schema A with custom PropertyOrder
	schemaA1 := &jsonschema.Schema{
		Type: "object",
		Properties: map[string]*jsonschema.Schema{
			"foo": {Type: "string"},
			"bar": {Type: "integer"},
		},
		PropertyOrder: []string{"foo", "bar"},
	}
	schemaA1Resolved, err := schemaA1.Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve schemaA1: %v", err)
	}

	schemaA2 := &jsonschema.Schema{
		Type: "object",
		Properties: map[string]*jsonschema.Schema{
			"foo": {Type: "string"},
			"bar": {Type: "integer"},
		},
		PropertyOrder: []string{"bar", "foo"},
	}
	schemaA2Resolved, err := schemaA2.Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve schemaA2: %v", err)
	}

	type compatTypeA struct {
		Foo string `json:"foo"`
		Bar int    `json:"bar"`
	}
	type compatTypeB struct {
		Foo string `json:"foo"`
		Bar int    `json:"bar"`
	}

	schemaCompatA, err := jsonschema.For[compatTypeA](nil)
	if err != nil {
		t.Fatalf("failed to create schemaCompatA: %v", err)
	}
	schemaCompatAResolved, err := schemaCompatA.Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve schemaCompatA: %v", err)
	}

	schemaCompatB, err := jsonschema.For[compatTypeB](nil)
	if err != nil {
		t.Fatalf("failed to create schemaCompatB: %v", err)
	}
	schemaCompatBResolved, err := schemaCompatB.Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve schemaCompatB: %v", err)
	}

	// Same fields declared in a different order. jsonschema.For builds the
	// "required" list in field order, so these produce ["foo","bar"] and
	// ["bar","foo"] respectively while being otherwise identical.
	type reorderTypeA struct {
		Foo string `json:"foo"`
		Bar int    `json:"bar"`
	}
	type reorderTypeB struct {
		Bar int    `json:"bar"`
		Foo string `json:"foo"`
	}

	schemaReorderA, err := jsonschema.For[reorderTypeA](nil)
	if err != nil {
		t.Fatalf("failed to create schemaReorderA: %v", err)
	}
	schemaReorderAResolved, err := schemaReorderA.Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve schemaReorderA: %v", err)
	}

	schemaReorderB, err := jsonschema.For[reorderTypeB](nil)
	if err != nil {
		t.Fatalf("failed to create schemaReorderB: %v", err)
	}
	schemaReorderBResolved, err := schemaReorderB.Resolve(nil)
	if err != nil {
		t.Fatalf("failed to resolve schemaReorderB: %v", err)
	}

	tests := []struct {
		name           string
		edges          func() []Edge
		expectErrorMsg string
	}{
		{
			name: "same Go type -> success",
			edges: func() []Edge {
				nodeA := &dummyNode{BaseNode: NewBaseNodeWithSchemas("A", "", NodeConfig{}, nil, schemaAResolved)}
				nodeB := &dummyNode{BaseNode: NewBaseNodeWithSchemas("B", "", NodeConfig{}, schemaAResolved, nil)}
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
				}
			},
		},
		{
			name: "different Go types -> error",
			edges: func() []Edge {
				nodeA := &dummyNode{BaseNode: NewBaseNodeWithSchemas("A", "", NodeConfig{}, nil, schemaAResolved)}
				nodeB := &dummyNode{BaseNode: NewBaseNodeWithSchemas("B", "", NodeConfig{}, schemaBResolved, nil)}
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
				}
			},
			expectErrorMsg: "schema mismatch on edge A -> B",
		},
		{
			name: "only one endpoint has schema -> success",
			edges: func() []Edge {
				nodeA := &dummyNode{BaseNode: NewBaseNodeWithSchemas("A", "", NodeConfig{}, nil, schemaAResolved)}
				nodeB := &dummyNode{BaseNode: NewBaseNodeWithSchemas("B", "", NodeConfig{}, nil, nil)}
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
				}
			},
		},
		{
			name: "differ only in PropertyOrder -> success",
			edges: func() []Edge {
				nodeA := &dummyNode{BaseNode: NewBaseNodeWithSchemas("A", "", NodeConfig{}, nil, schemaA1Resolved)}
				nodeB := &dummyNode{BaseNode: NewBaseNodeWithSchemas("B", "", NodeConfig{}, schemaA2Resolved, nil)}
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
				}
			},
		},
		{
			name: "different Go types with same fields -> success",
			edges: func() []Edge {
				nodeA := &dummyNode{BaseNode: NewBaseNodeWithSchemas("A", "", NodeConfig{}, nil, schemaCompatAResolved)}
				nodeB := &dummyNode{BaseNode: NewBaseNodeWithSchemas("B", "", NodeConfig{}, schemaCompatBResolved, nil)}
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
				}
			},
		},
		{
			name: "differ only in required order -> success",
			edges: func() []Edge {
				nodeA := &dummyNode{BaseNode: NewBaseNodeWithSchemas("A", "", NodeConfig{}, nil, schemaReorderAResolved)}
				nodeB := &dummyNode{BaseNode: NewBaseNodeWithSchemas("B", "", NodeConfig{}, schemaReorderBResolved, nil)}
				return []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
				}
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New("test_wf", tc.edges())
			if tc.expectErrorMsg != "" {
				if err == nil {
					t.Fatalf("expected error containing %q, got nil", tc.expectErrorMsg)
				}
				if !strings.Contains(err.Error(), tc.expectErrorMsg) {
					t.Errorf("expected error to contain %q, got: %v", tc.expectErrorMsg, err)
				}
			} else {
				if err != nil {
					t.Fatalf("expected no error, got: %v", err)
				}
			}
		})
	}
}

func TestStaticSchemaValidation_LiteralArrayOrder(t *testing.T) {
	for _, keyword := range []string{"enum", "const"} {
		for _, name := range []string{"required", "type"} {
			t.Run(keyword+"/"+name, func(t *testing.T) {
				output := map[string]any{name: []string{"a", "b"}}
				input := map[string]any{name: []string{"b", "a"}}
				resolve := func(value any) *jsonschema.Resolved {
					t.Helper()
					schema := &jsonschema.Schema{Enum: []any{value}}
					if keyword == "const" {
						schema = &jsonschema.Schema{Const: &value}
					}
					resolved, err := schema.Resolve(nil)
					if err != nil {
						t.Fatalf("failed to resolve schema: %v", err)
					}
					return resolved
				}
				outputSchema := resolve(output)
				inputSchema := resolve(input)
				if err := outputSchema.Validate(output); err != nil {
					t.Fatalf("output schema rejected its own literal: %v", err)
				}
				if err := inputSchema.Validate(output); err == nil {
					t.Fatal("input schema accepted a literal with a different array order")
				}
				nodeA := &dummyNode{BaseNode: NewBaseNodeWithSchemas("A", "", NodeConfig{}, nil, outputSchema)}
				nodeB := &dummyNode{BaseNode: NewBaseNodeWithSchemas("B", "", NodeConfig{}, inputSchema, nil)}
				_, err := New("test_wf", []Edge{
					{From: Start, To: nodeA},
					{From: nodeA, To: nodeB},
				})
				if err == nil || !strings.Contains(err.Error(), "schema mismatch on edge A -> B") {
					t.Fatalf("New() error = %v, want schema mismatch on edge A -> B", err)
				}
			})
		}
	}
}

type customTestRoute struct{}

func (customTestRoute) Matches(*session.Event) bool { return false }

type customBoolStringer bool

func (customBoolStringer) String() string { return "yes" }

func TestSummarizeOutgoingEdges(t *testing.T) {
	from := newDummyNode("from")
	targets := make([]Node, 13)
	for i := range targets {
		targets[i] = newDummyNode("n" + strings.Repeat("x", i+1))
	}

	edges := []Edge{
		{From: from, To: targets[0]},
		{From: from, To: targets[1], Route: Default},
		{From: from, To: targets[2], Route: StringRoute("billing")},
		{From: from, To: targets[3], Route: BoolRoute(true)},
		{From: from, To: targets[4], Route: IntRoute(7)},
		{From: from, To: targets[5], Route: MultiRoute[string]{"a", "b"}},
		{From: from, To: targets[6], Route: MultiRoute[bool]{false}},
		{From: from, To: targets[7], Route: MultiRoute[int]{8}},
		{From: from, To: targets[8], Route: MultiRoute[any]{"dyn", true, nil, Default}},
		{From: from, To: targets[9], Route: MultiRoute[StringRoute]{"sr"}},
		{From: from, To: targets[10], Route: MultiRoute[BoolRoute]{true}},
		{From: from, To: targets[11], Route: MultiRoute[customBoolStringer]{true}},
		{From: from, To: targets[12], Route: MultiRoute[string]{}},
	}
	edges = append(edges,
		Edge{From: from, To: newDummyNode("custom"), Route: customTestRoute{}},
		Edge{From: from, To: newDummyNode("multi-int-route"), Route: MultiRoute[IntRoute]{9}},
	)

	got := summarizeOutgoingEdges(edges)
	want := workflowroute.OutgoingSummary{
		HasUnrouted: true,
		HasDefault:  true,
		Routes: []workflowroute.Value{
			{Kind: workflowroute.KindString, Label: `"billing"`},
			{Kind: workflowroute.KindBool, Label: "true"},
			{Kind: workflowroute.KindInt, Label: "7"},
			{Kind: workflowroute.KindString, Label: `"a"`},
			{Kind: workflowroute.KindString, Label: `"b"`},
			{Kind: workflowroute.KindBool, Label: "false"},
			{Kind: workflowroute.KindInt, Label: "8"},
			{Kind: workflowroute.KindString, Label: `"dyn"`},
			{Kind: workflowroute.KindBool, Label: "true"},
			{Kind: workflowroute.KindOther, Label: "<nil>"},
			{Kind: workflowroute.KindOther, Label: "Default"},
			{Kind: workflowroute.KindString, Label: `"sr"`},
			{Kind: workflowroute.KindBool, Label: "true"},
			{Kind: workflowroute.KindOther, Label: "workflow.customBoolStringer"},
			{Kind: workflowroute.KindOther, Label: "[]"},
			{Kind: workflowroute.KindOther, Label: "workflow.customTestRoute"},
			{Kind: workflowroute.KindInt, Label: "9"},
		},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("summarizeOutgoingEdges() mismatch (-want +got):\n%s", diff)
	}
}

type failingEdgeValidatorNode struct {
	BaseNode
}

func (n *failingEdgeValidatorNode) Run(_ agent.Context, _ any) iter.Seq2[*session.Event, error] {
	return func(func(*session.Event, error) bool) {}
}

func TestValidateNodeOutgoingEdgesDeterministicOrder(t *testing.T) {
	workflowroute.Register(func(node any, out workflowroute.OutgoingSummary) error {
		if fn, ok := node.(*failingEdgeValidatorNode); ok && len(out.Routes) > 0 {
			return errors.New("edge validation failed for " + fn.Name())
		}
		return nil
	})

	alpha := &failingEdgeValidatorNode{BaseNode: NewBaseNode("alpha", "", NodeConfig{})}
	zeta := &failingEdgeValidatorNode{BaseNode: NewBaseNode("zeta", "", NodeConfig{})}
	sink := newDummyNode("sink")

	_, err := New("wf", []Edge{
		{From: Start, To: zeta},
		{From: Start, To: alpha},
		{From: zeta, To: sink, Route: StringRoute("z")},
		{From: alpha, To: sink, Route: StringRoute("a")},
	})
	if err == nil || !strings.Contains(err.Error(), "edge validation failed for alpha") {
		t.Fatalf("New() error = %v, want deterministic alpha failure first", err)
	}
}

func TestWorkflowEdge_PreservesLargeInt64(t *testing.T) {
	type idPayload struct {
		ID int64 `json:"id"`
	}
	objSchema := &jsonschema.Schema{
		Type: "object",
		Properties: map[string]*jsonschema.Schema{
			"id": {Type: "integer"},
		},
		Required: []string{"id"},
	}
	exactConst := any(int64(9007199254740993))
	exactObjSchema := &jsonschema.Schema{
		Type: "object",
		Properties: map[string]*jsonschema.Schema{
			"id": {Type: "integer", Const: &exactConst},
		},
		Required: []string{"id"},
	}

	tests := []struct {
		name      string
		id        int64
		src       string // "typed", "json", "projected"
		inSchema  *jsonschema.Schema
		outSchema *jsonschema.Schema
	}{
		{name: "ordinary_typed_no_schema", id: 42, src: "typed"},
		{name: "ordinary_typed_with_schema", id: 42, src: "typed", inSchema: objSchema},
		{name: "ordinary_json_with_schema", id: 42, src: "json", inSchema: objSchema},
		{name: "ordinary_projected_no_schema", id: 42, src: "projected", outSchema: objSchema},
		{name: "large_typed_with_schema", id: 9007199254740993, src: "typed", inSchema: objSchema},
		{name: "large_negative_typed_with_schema", id: -9007199254740993, src: "typed", inSchema: objSchema},
		{name: "large_json_with_schema", id: 9007199254740993, src: "json", inSchema: objSchema},
		{name: "large_projected_no_schema", id: 9007199254740993, src: "projected", outSchema: objSchema},
		{name: "large_typed_exact_const_schema", id: 9007199254740993, src: "typed", inSchema: exactObjSchema},
		{name: "large_json_exact_const_schema", id: 9007199254740993, src: "json", inSchema: exactObjSchema},
		{name: "large_projected_exact_const_schema", id: 9007199254740993, src: "projected", outSchema: exactObjSchema},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var producer *FunctionNode
			switch tc.src {
			case "typed":
				producer = NewFunctionNode("source", func(agent.Context, any) (idPayload, error) {
					return idPayload{ID: tc.id}, nil
				}, NodeConfig{})
			case "json":
				producer = NewFunctionNode("source", func(agent.Context, any) (string, error) {
					return `{"id":` + strconv.FormatInt(tc.id, 10) + `}`, nil
				}, NodeConfig{})
			case "projected":
				var err error
				producer, err = NewFunctionNodeWithSchema("source", func(agent.Context, any) (string, error) {
					return `{"id":` + strconv.FormatInt(tc.id, 10) + `}`, nil
				}, nil, tc.outSchema, NodeConfig{})
				if err != nil {
					t.Fatalf("NewFunctionNodeWithSchema(source): %v", err)
				}
			}

			var got int64
			var called bool
			sink, err := NewFunctionNodeWithSchema("sink", func(_ agent.Context, in idPayload) (any, error) {
				called = true
				got = in.ID
				return nil, nil
			}, tc.inSchema, nil, NodeConfig{})
			if err != nil {
				t.Fatalf("NewFunctionNodeWithSchema(sink): %v", err)
			}

			w := mustNew(t, Chain(Start, producer, sink))
			for _, err := range w.Run(newSeededMockCtx(t)) {
				if err != nil {
					t.Fatalf("w.Run() error = %v", err)
				}
			}
			if !called {
				t.Fatal("sink was not called")
			}
			if got != tc.id {
				t.Errorf("sink got ID = %d, want %d", got, tc.id)
			}
		})
	}

	t.Run("exact_const_schema_rejects_rounded_value", func(t *testing.T) {
		producer := NewFunctionNode("source", func(agent.Context, any) (idPayload, error) {
			return idPayload{ID: 9007199254740992}, nil
		}, NodeConfig{})
		sink, err := NewFunctionNodeWithSchema("sink", func(_ agent.Context, in idPayload) (any, error) {
			return in, nil
		}, exactObjSchema, nil, NodeConfig{})
		if err != nil {
			t.Fatalf("NewFunctionNodeWithSchema(sink): %v", err)
		}
		w := mustNew(t, Chain(Start, producer, sink))
		var runErr error
		for _, err := range w.Run(newSeededMockCtx(t)) {
			if err != nil {
				runErr = err
				break
			}
		}
		if runErr == nil {
			t.Fatal("expected const schema rejection for 9007199254740992, got nil")
		}
	})
}
