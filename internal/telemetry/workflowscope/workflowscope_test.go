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

package workflowscope

import (
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/internal/telemetry/experimental"
	"google.golang.org/adk/v2/internal/telemetry/telemetryenv"
	"google.golang.org/adk/v2/internal/telemetry/tokenusage"
)

func TestNilScope(t *testing.T) {
	var s *Scope
	s.AddInferenceCall()
	s.AddToolCall()
	s.AddCompaction()
	s.AddSkillLoad()
	s.AddTokens(tokenusage.Usage{Input: 10, Output: 5})

	if got := s.RootAgentName(); got != "" {
		t.Errorf("RootAgentName() = %q, want empty", got)
	}
	if got := s.WorkflowName(); got != "" {
		t.Errorf("WorkflowName() = %q, want empty", got)
	}
	if s.Nested() {
		t.Error("Nested() = true, want false")
	}
	if got := s.Features(); got != 0 {
		t.Errorf("Features() = %v, want 0", got)
	}
	if got := s.InferenceCalls(); got != 0 {
		t.Errorf("InferenceCalls() = %d, want 0", got)
	}
	if got := s.ToolCalls(); got != 0 {
		t.Errorf("ToolCalls() = %d, want 0", got)
	}
	if got := s.Compactions(); got != 0 {
		t.Errorf("Compactions() = %d, want 0", got)
	}
	if got := s.SkillLoads(); got != 0 {
		t.Errorf("SkillLoads() = %d, want 0", got)
	}
	if got, ok := s.Tokens(); ok || cmp.Diff(tokenusage.Usage{}, got) != "" {
		t.Errorf("Tokens() = (%+v, %t), want (zero, false)", got, ok)
	}
}

func TestContextRoundTrip(t *testing.T) {
	if got := FromContext(t.Context()); got != nil {
		t.Fatalf("FromContext(plain) = %v, want nil", got)
	}
	s := New(nil, "root")
	ctx := NewContext(t.Context(), s)
	if got := FromContext(ctx); got != s {
		t.Fatalf("FromContext(ctx) = %p, want %p", got, s)
	}
}

func TestInheritanceAndGating(t *testing.T) {
	t.Run("disabled skips hot-path accumulation and nested inherits off snapshot", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "")

		root := New(nil, "root")
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true") // mid-turn flip must not affect nested scope
		child := New(root, "child")

		if root.Nested() {
			t.Error("root.Nested() = true, want false")
		}
		if !child.Nested() {
			t.Error("child.Nested() = false, want true")
		}
		if child.RootAgentName() != "root" || child.WorkflowName() != "child" {
			t.Errorf("child names = (%q, %q), want (root, child)", child.RootAgentName(), child.WorkflowName())
		}
		if child.Features() != 0 {
			t.Errorf("child.Features() = %v, want 0 (inherited from root)", child.Features())
		}

		child.AddInferenceCall()
		child.AddToolCall()
		child.AddTokens(tokenusage.Usage{Input: 40, Output: 10})

		if root.InferenceCalls() != 0 || root.ToolCalls() != 0 || child.InferenceCalls() != 0 || child.ToolCalls() != 0 {
			t.Errorf("counts = root(%d,%d) child(%d,%d), want all 0",
				root.InferenceCalls(), root.ToolCalls(), child.InferenceCalls(), child.ToolCalls())
		}
		if _, reported := child.tokens.Snapshot(); reported {
			t.Error("tokens accumulated despite features disabled")
		}
	})

	t.Run("token_usage only skips workflow counts and tokens", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "token_usage")

		s := New(nil, "root")
		s.AddInferenceCall()
		s.AddToolCall()
		s.AddTokens(tokenusage.Usage{Input: 40, Output: 10})

		if s.InferenceCalls() != 0 || s.ToolCalls() != 0 {
			t.Errorf("counts = (%d, %d), want (0, 0)", s.InferenceCalls(), s.ToolCalls())
		}
		if _, reported := s.tokens.Snapshot(); reported {
			t.Error("tokens accumulated despite workflow disabled")
		}
		// Direct write still hidden by Tokens() read-time gate.
		s.tokens.Add(tokenusage.Usage{Input: 40, Output: 10})
		if _, ok := s.Tokens(); ok {
			t.Error("Tokens() reported true despite workflow disabled")
		}
	})

	t.Run("workflow only accumulates counts but skips tokens on write and read", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "workflow")

		s := New(nil, "root")
		s.AddInferenceCall()
		s.AddToolCall()
		s.AddCompaction()
		s.AddSkillLoad()
		s.AddTokens(tokenusage.Usage{Input: 40, Output: 10})

		if s.InferenceCalls() != 1 || s.ToolCalls() != 1 || s.Compactions() != 0 || s.SkillLoads() != 0 {
			t.Errorf("counts = (%d, %d, %d, %d), want (1, 1, 0, 0)", s.InferenceCalls(), s.ToolCalls(), s.Compactions(), s.SkillLoads())
		}
		if _, reported := s.tokens.Snapshot(); reported {
			t.Error("tokens accumulated despite token_usage disabled")
		}
		// Direct write still hidden by Tokens() read-time gate.
		s.tokens.Add(tokenusage.Usage{Input: 40, Output: 10})
		if _, ok := s.Tokens(); ok {
			t.Error("Tokens() reported true despite token_usage disabled")
		}
	})

	t.Run("compaction only skips workflow compactions", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "compaction")

		s := New(nil, "root")
		s.AddCompaction()
		if s.Compactions() != 0 {
			t.Errorf("Compactions() = %d, want 0 when workflow disabled", s.Compactions())
		}
	})

	t.Run("skills only skips workflow skill loads", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "skills")

		s := New(nil, "root")
		s.AddSkillLoad()
		if s.SkillLoads() != 0 {
			t.Errorf("SkillLoads() = %d, want 0 when workflow disabled", s.SkillLoads())
		}
	})

	t.Run("enabled rolls up concurrently across three nested scopes and ignores unreported usage", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")

		root := New(nil, "outer")
		mid := New(root, "mid")
		inner := New(mid, "inner")
		if !inner.Features().Has(experimental.Workflow | experimental.TokenUsage | experimental.Compaction | experimental.Skills) {
			t.Fatalf("inner.Features() = %v, want Workflow|TokenUsage|Compaction|Skills", inner.Features())
		}

		const workers = 4
		var wg sync.WaitGroup
		for range workers {
			wg.Go(func() {
				inner.AddInferenceCall()
				inner.AddToolCall()
				inner.AddCompaction()
				inner.AddSkillLoad()
				inner.AddTokens(tokenusage.Usage{Input: 10, Output: 3, CacheRead: 2, Reasoning: 1, ToolInput: 1})
				inner.AddTokens(tokenusage.Usage{CacheRead: 99, ToolInput: 99}) // unreported: ignored
			})
		}
		wg.Wait()

		for _, s := range []*Scope{inner, mid, root} {
			if got := s.RootAgentName(); got != "outer" {
				t.Errorf("%s RootAgentName() = %q, want outer", s.WorkflowName(), got)
			}
			if s.InferenceCalls() != workers || s.ToolCalls() != workers || s.Compactions() != workers || s.SkillLoads() != workers {
				t.Errorf("%s counts = (%d, %d, %d, %d), want (%d, %d, %d, %d)",
					s.WorkflowName(), s.InferenceCalls(), s.ToolCalls(), s.Compactions(), s.SkillLoads(), workers, workers, workers, workers)
			}
			got, ok := s.Tokens()
			if !ok {
				t.Fatalf("%s Tokens() ok = false, want true", s.WorkflowName())
			}
			want := tokenusage.Usage{Input: 40, Output: 12, CacheRead: 8, Reasoning: 4, ToolInput: 4}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("%s Tokens() mismatch (-want +got):\n%s", s.WorkflowName(), diff)
			}
		}
	})
}
