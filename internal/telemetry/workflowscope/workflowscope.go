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

// Package workflowscope carries per-workflow telemetry rollup state on a
// [context.Context].
package workflowscope

import (
	"context"
	"sync/atomic"

	"google.golang.org/adk/v2/internal/telemetry/experimental"
	"google.golang.org/adk/v2/internal/telemetry/tokenusage"
)

type ctxKey struct{}

// Scope holds inclusive totals for one active invoke_workflow span and links to
// any enclosing workflow so nested activity rolls up to every ancestor. Nested
// scopes inherit their root's experimental feature snapshot. Safe for
// concurrent use across parallel branches; a nil *Scope returns zero values and
// ignores updates.
type Scope struct {
	parent         *Scope
	rootAgentName  string
	workflowName   string
	features       experimental.Features
	inferenceCalls atomic.Int64
	toolCalls      atomic.Int64
	compactions    atomic.Int64
	skillLoads     atomic.Int64
	tokens         tokenusage.Accumulator
}

// New creates a Scope for workflowName. When parent is non-nil, the new scope
// inherits parent's root agent name and experimental feature snapshot;
// otherwise workflowName is the root agent name and features are read from the
// environment.
func New(parent *Scope, workflowName string) *Scope {
	rootAgentName := workflowName
	var features experimental.Features
	if parent != nil {
		rootAgentName = parent.rootAgentName
		features = parent.features
	} else {
		features = experimental.Read()
	}
	return &Scope{
		parent:        parent,
		rootAgentName: rootAgentName,
		workflowName:  workflowName,
		features:      features,
	}
}

// NewContext returns a context carrying s.
func NewContext(ctx context.Context, s *Scope) context.Context {
	return context.WithValue(ctx, ctxKey{}, s)
}

// FromContext returns the active Scope carried by ctx, or nil if none.
func FromContext(ctx context.Context) *Scope {
	s, _ := ctx.Value(ctxKey{}).(*Scope)
	return s
}

// RootAgentName returns the name the outermost scope in this chain was created
// with, or "" when s is nil. With the default schema that is the outermost
// runner's root agent, also after a transfer hands the turn to another agent.
// With the legacy schema the runner opens no scope, so it is the outermost
// WorkflowAgent.
func (s *Scope) RootAgentName() string {
	if s == nil {
		return ""
	}
	return s.rootAgentName
}

// WorkflowName returns the name of this workflow scope, or "" when s is nil.
func (s *Scope) WorkflowName() string {
	if s == nil {
		return ""
	}
	return s.workflowName
}

// Nested reports whether this scope is enclosed by a parent workflow scope.
func (s *Scope) Nested() bool {
	return s != nil && s.parent != nil
}

// Features returns the experimental feature snapshot captured for this scope
// chain, or 0 when s is nil.
func (s *Scope) Features() experimental.Features {
	if s == nil {
		return 0
	}
	return s.features
}

// InferenceCalls returns the inclusive inference call count recorded on s.
func (s *Scope) InferenceCalls() int64 {
	if s == nil {
		return 0
	}
	return s.inferenceCalls.Load()
}

// ToolCalls returns the inclusive tool call count recorded on s.
func (s *Scope) ToolCalls() int64 {
	if s == nil {
		return 0
	}
	return s.toolCalls.Load()
}

// Compactions returns the inclusive compaction count recorded on s.
func (s *Scope) Compactions() int64 {
	if s == nil {
		return 0
	}
	return s.compactions.Load()
}

// SkillLoads returns the inclusive skill load count recorded on s.
func (s *Scope) SkillLoads() int64 {
	if s == nil {
		return 0
	}
	return s.skillLoads.Load()
}

// Tokens returns the accumulated token totals and whether any call reported
// usage. Returns (zero, false) when s is nil or workflow token rollups are
// disabled.
func (s *Scope) Tokens() (tokenusage.Usage, bool) {
	if s == nil || !s.features.Has(experimental.Workflow|experimental.TokenUsage) {
		return tokenusage.Usage{}, false
	}
	return s.tokens.Snapshot()
}

// AddInferenceCall increments the inference call count on s and every enclosing
// scope when experimental workflow metrics are enabled.
func (s *Scope) AddInferenceCall() {
	if s == nil || !s.features.Has(experimental.Workflow) {
		return
	}
	for cur := s; cur != nil; cur = cur.parent {
		cur.inferenceCalls.Add(1)
	}
}

// AddToolCall increments the tool call count on s and every enclosing scope
// when experimental workflow metrics are enabled.
func (s *Scope) AddToolCall() {
	if s == nil || !s.features.Has(experimental.Workflow) {
		return
	}
	for cur := s; cur != nil; cur = cur.parent {
		cur.toolCalls.Add(1)
	}
}

// AddTokens adds reported token usage to s and every enclosing scope when
// experimental workflow token metrics are enabled.
func (s *Scope) AddTokens(u tokenusage.Usage) {
	if s == nil || !u.Reported() || !s.features.Has(experimental.Workflow|experimental.TokenUsage) {
		return
	}
	for cur := s; cur != nil; cur = cur.parent {
		cur.tokens.Add(u)
	}
}

// AddCompaction increments the compaction count on s and every enclosing scope
// when experimental workflow compaction metrics are enabled.
func (s *Scope) AddCompaction() {
	if s == nil || !s.features.Has(experimental.Workflow|experimental.Compaction) {
		return
	}
	for cur := s; cur != nil; cur = cur.parent {
		cur.compactions.Add(1)
	}
}

// AddSkillLoad increments the skill load count on s and every enclosing scope
// when experimental workflow skill metrics are enabled.
func (s *Scope) AddSkillLoad() {
	if s == nil || !s.features.Has(experimental.Workflow|experimental.Skills) {
		return
	}
	for cur := s; cur != nil; cur = cur.parent {
		cur.skillLoads.Add(1)
	}
}
