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

// Package toolscope carries per-call telemetry state for an active
// execute_tool span on a [context.Context].
package toolscope

import (
	"cmp"
	"context"
	"sync"
)

type ctxKey struct{}

// HallucinatedPlaceholder replaces unconfirmed LLM-supplied values when
// bounded cardinality is required (such as metric attributes).
const HallucinatedPlaceholder = "<hallucinated>"

// MaybeHallucinated wraps an LLM-supplied string so telemetry consumers must
// explicitly choose between the raw model input ([MaybeHallucinated.Raw], for
// span attributes) and a cardinality-bounded value
// ([MaybeHallucinated.Bounded], which returns [HallucinatedPlaceholder] until
// confirmed against a trusted source). Mirrors adk-python's _hallucination.py.
type MaybeHallucinated struct {
	raw       string
	confirmed bool
}

// Unconfirmed wraps a raw LLM-supplied value that has not been verified.
func Unconfirmed(raw string) MaybeHallucinated {
	return MaybeHallucinated{raw: raw}
}

// Confirmed wraps a value verified against a trusted source.
func Confirmed(value string) MaybeHallucinated {
	return MaybeHallucinated{raw: value, confirmed: true}
}

// Raw returns the underlying value as supplied or confirmed.
func (m MaybeHallucinated) Raw() string {
	return m.raw
}

// Bounded returns the value when confirmed, or [HallucinatedPlaceholder]
// otherwise.
func (m MaybeHallucinated) Bounded() string {
	if m.confirmed {
		return m.raw
	}
	return HallucinatedPlaceholder
}

// Confirmed reports whether the value has been verified against a trusted source.
func (m MaybeHallucinated) Confirmed() bool {
	return m.confirmed
}

// SkillKind identifies the skill operation attached to an execute_tool span.
type SkillKind uint8

const (
	// SkillKindNone indicates no skill operation was attached to the tool span.
	SkillKindNone SkillKind = iota
	// SkillKindLoad indicates a load_skill operation.
	SkillKindLoad
	// SkillKindResourceLoad indicates a load_skill_resource operation.
	SkillKindResourceLoad
)

// Skill holds a snapshot of skill telemetry attached to an execute_tool span.
type Skill struct {
	Kind         SkillKind
	Name         MaybeHallucinated
	ResourcePath MaybeHallucinated
	Description  string
}

// Scope holds per-call telemetry state for one active execute_tool span.
// Safe for concurrent use; a nil *Scope returns zero values and ignores updates.
type Scope struct {
	mu    sync.Mutex
	skill Skill
}

// New creates a Scope for an active execute_tool span.
func New() *Scope {
	return &Scope{}
}

// NewContext returns a context carrying s. Passing a nil s shadows any outer
// Scope so nested spans do not inherit an enclosing tool scope.
func NewContext(ctx context.Context, s *Scope) context.Context {
	return context.WithValue(ctx, ctxKey{}, s)
}

// FromContext returns the active Scope carried by ctx, or nil if none.
func FromContext(ctx context.Context) *Scope {
	s, _ := ctx.Value(ctxKey{}).(*Scope)
	return s
}

// Skill returns a snapshot of the skill telemetry attached to s, or the zero
// Skill (Kind == SkillKindNone) when s is nil or none was attached.
func (s *Scope) Skill() Skill {
	if s == nil {
		return Skill{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.skill
}

// TrackSkillLoad attaches unconfirmed skill-load telemetry for skillName to s.
func (s *Scope) TrackSkillLoad(skillName string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.skill = Skill{
		Kind: SkillKindLoad,
		Name: Unconfirmed(skillName),
	}
	s.mu.Unlock()
}

// ConfirmSkillLoad confirms the tracked skill load against a trusted source
// and records its resolved description. It is a no-op unless s is tracking a
// skill load.
func (s *Scope) ConfirmSkillLoad(name, description string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	if s.skill.Kind == SkillKindLoad {
		s.skill.Name = Confirmed(cmp.Or(name, s.skill.Name.raw))
		s.skill.Description = description
	}
	s.mu.Unlock()
}

// TrackSkillResourceLoad attaches unconfirmed skill-resource-load telemetry for
// skillName and resourcePath to s.
func (s *Scope) TrackSkillResourceLoad(skillName, resourcePath string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.skill = Skill{
		Kind:         SkillKindResourceLoad,
		Name:         Unconfirmed(skillName),
		ResourcePath: Unconfirmed(resourcePath),
	}
	s.mu.Unlock()
}

// ConfirmSkillResourceLoad confirms the tracked skill and resource path after
// the resource is found in its source. It is a no-op unless s is tracking a
// skill resource load.
func (s *Scope) ConfirmSkillResourceLoad() {
	if s == nil {
		return
	}
	s.mu.Lock()
	if s.skill.Kind == SkillKindResourceLoad {
		s.skill.Name = Confirmed(s.skill.Name.raw)
		s.skill.ResourcePath = Confirmed(s.skill.ResourcePath.raw)
	}
	s.mu.Unlock()
}
