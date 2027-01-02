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

package agent

import (
	"context"

	"google.golang.org/adk/v2/internal/adkcontext"
)

// RunLineage identifies one execution of [Agent.Run] or one workflow run.
// Each execution of Workflow.Run, Workflow.RunNode or Workflow.Resume creates
// a lineage, except for the synthetic workflow around a standalone agent.
//
// The body and callbacks of one activation share the same lineage, including
// before-agent, after-agent, agent-error, model and tool callbacks. Workflow
// nodes share their workflow's lineage until they enter another agent or
// workflow. Repeated and concurrent runs of the same agent have distinct values.
//
// A RunLineage is immutable and comparable with ==. It can be used as a map
// key within one process. Its identity cannot be serialized or persisted.
// The zero value represents no run.
type RunLineage struct {
	node *adkcontext.RunLineageNode
}

// RunLineageFromContext returns the innermost run from which ctx was derived.
// It returns the zero value and false if ctx is nil, has no lineage, or a
// wrapper panics during lookup.
//
// Like [IdentityFromContext], this reports context derivation and trusts
// wrappers to forward values faithfully. It does not authenticate the caller.
func RunLineageFromContext(ctx context.Context) (RunLineage, bool) {
	node := adkcontext.LineageNodeFromContext(ctx)
	return RunLineage{node: node}, node != nil
}

// Parent returns the enclosing agent or workflow run whose context was
// passed to this run. The link survives goroutine handoffs, [context.WithoutCancel],
// any depth of [context.WithValue], and wrappers that forward context values,
// including value types and wrappers with multiple fields or locks.
//
// Parent returns the zero value and false for a zero lineage or a root run.
// Starting a run with an unrelated context such as [context.Background]
// makes it a root even when another agent starts it.
func (l RunLineage) Parent() (RunLineage, bool) {
	parent := adkcontext.ParentRunLineageNode(l.node)
	return RunLineage{node: parent}, parent != nil
}
