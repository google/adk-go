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

import (
	"context"
	"testing"

	"google.golang.org/adk/v2/platform"
)

func TestWithNewRunLineage(t *testing.T) {
	ctx := platform.WithUUIDProvider(t.Context(), func() string {
		t.Fatal("lineage consumed an application UUID")
		return ""
	})
	ctx = context.WithValue(ctx, IdentityKey, "identity")
	rootCtx, root := WithNewRunLineage(ctx)
	childCtx, child := WithNewRunLineage(rootCtx)
	if root == nil || child == nil || child == root || ParentRunLineageNode(child) != root || ParentRunLineageNode(root) != nil {
		t.Fatal("expected distinct nodes linked to their parent")
	}
	if LineageNodeFromContext(rootCtx) != root || LineageNodeFromContext(childCtx) != child {
		t.Error("lineage lookup did not return the node created for that context")
	}
	if childCtx.Value(IdentityKey) != "identity" {
		t.Error("lineage shadowed the identity key")
	}
}

func TestInvalidRunLineageNode(t *testing.T) {
	ctx, parent := WithNewRunLineage(t.Context())
	for _, node := range []*RunLineageNode{nil, {}, {parent: parent, valid: false}} {
		if ParentRunLineageNode(node) != nil {
			t.Error("invalid node exposed a parent")
		}
		if BindRunLineage(ctx, node) != ctx {
			t.Error("invalid node shadowed the current run")
		}
		if LineageNodeFromContext(context.WithValue(ctx, runLineageKey{}, runLineageValue{node: node})) != nil {
			t.Error("lookup accepted an invalid node")
		}
	}
}
