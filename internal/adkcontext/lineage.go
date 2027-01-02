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

package adkcontext

import "context"

// runLineageKey is an unexported type in an internal package, so code outside
// the google.golang.org/adk/v2 import-path tree cannot declare an equal key.
// Go scopes internal/ by import path rather than by module.
//
// Like the identity stored under [IdentityKey], run lineage records context
// derivation. It is not an authentication boundary. A wrapper in the chain can
// retain the key it sees during a Value lookup and later replay or substitute
// a previously observed value.
type runLineageKey struct{}

// A wrapper can copy the context value by reflection. Keep the node pointer
// private so copying the value preserves the run's identity.
type runLineageValue struct {
	node *RunLineageNode
}

// RunLineageNode links one run to its parent without retaining either context.
// Nodes are immutable and compared by pointer.
type RunLineageNode struct {
	parent *RunLineageNode
	valid  bool // A zero node created through reflection does not represent a run.
}

// ParentRunLineageNode returns the enclosing run, or nil for a root, nil,
// or invalid node.
func ParentRunLineageNode(n *RunLineageNode) *RunLineageNode {
	if n == nil || !n.valid {
		return nil
	}
	return n.parent
}

// LineageNodeFromContext returns nil if ctx has no run or a wrapper panics.
func LineageNodeFromContext(ctx context.Context) *RunLineageNode {
	node, _ := Recovered(func() *RunLineageNode {
		v, ok := ctx.Value(runLineageKey{}).(runLineageValue)
		if !ok || v.node == nil || !v.node.valid {
			return nil
		}
		return v.node
	})
	return node
}

// NewRunLineageNode creates a child of the run in ctx. A workflow records
// its parent at entry, before the scheduler creates the nodes' context.
func NewRunLineageNode(ctx context.Context) *RunLineageNode {
	return &RunLineageNode{parent: LineageNodeFromContext(ctx), valid: true}
}

// BindRunLineage returns ctx unchanged for a nil or zero node.
// Otherwise it derives a context carrying n as its innermost run.
func BindRunLineage(ctx context.Context, n *RunLineageNode) context.Context {
	if n == nil || !n.valid {
		return ctx
	}
	return context.WithValue(ctx, runLineageKey{}, runLineageValue{node: n})
}

// WithNewRunLineage derives a context for a new child of the run in ctx.
func WithNewRunLineage(ctx context.Context) (context.Context, *RunLineageNode) {
	node := NewRunLineageNode(ctx)
	return BindRunLineage(ctx, node), node
}
