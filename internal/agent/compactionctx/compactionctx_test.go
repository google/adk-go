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

package compactionctx

import (
	"context"
	"sync"
	"testing"
	"time"

	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

type stubSummarizer struct{ name string }

func (*stubSummarizer) SummarizeEvents(context.Context, []*session.Event) (compaction.SummarizeResult, error) {
	return compaction.SummarizeResult{}, nil
}

func TestFromContextWithoutRuntime(t *testing.T) {
	t.Parallel()

	rt := FromContext(context.Background())
	if rt != nil {
		t.Errorf("FromContext() = %v on a bare context, want nil", rt)
	}
	// The nil receiver must answer, not panic: every caller reaches these
	// through a context that may not carry a runtime.
	if rt.Configured() || rt.Enabled() || rt.AlreadyCompacted() {
		t.Error("a nil runtime reported itself as usable")
	}
	rt.MarkCompacted() // must not panic
}

func TestRoundTrip(t *testing.T) {
	t.Parallel()

	want := New(&compaction.Config{CompactionInterval: 2}, session.InMemoryService())
	got := FromContext(ToContext(context.Background(), want))
	if got != want {
		t.Fatalf("FromContext() returned %v, want the runtime that was stored", got)
	}
	if !got.Configured() {
		t.Error("Configured() = false for a runtime with a config")
	}
}

// TestMarkCompactedIsSafeUnderConcurrency covers the reason this is an atomic
// rather than a plain bool: sub-agents in a parallel workflow share one runtime.
func TestMarkCompactedIsSafeUnderConcurrency(t *testing.T) {
	t.Parallel()

	rt := New(&compaction.Config{CompactionInterval: 1}, nil)
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() {
			rt.MarkCompacted()
			_ = rt.AlreadyCompacted()
		})
	}
	wg.Wait()
	if !rt.AlreadyCompacted() {
		t.Error("AlreadyCompacted() = false after MarkCompacted()")
	}
}

// TestProgressGateReArmsOnceThePromptRecovers pins that one compaction does not
// disarm compaction for the rest of a long turn.
//
// The gate used to compare prompt sizes, refusing anything not smaller than the
// size the last compaction ran at. A turn that kept growing therefore never
// compacted again, however large it got, which is the opposite of what the gate
// is for: a tool loop ran to 45,056 tokens against a 2,000 threshold after two
// compactions had visibly worked.
func TestProgressGateReArmsOnceThePromptRecovers(t *testing.T) {
	t.Parallel()

	rt := New(&compaction.Config{TokenThreshold: 1000, EventRetentionSize: 2}, nil)

	if !rt.GateFor("a", "", "").AllowAt() {
		t.Fatal("AllowAt() = false before any compaction, want true")
	}
	rt.GateFor("a", "", "").RecordAt(2000)

	// Still above the threshold, so the compaction has not been shown to work
	// and another one would summarize a little more to no effect.
	if rt.GateFor("a", "", "").AllowAt() {
		t.Error("AllowAt() = true straight after a compaction, want false")
	}

	// The prompt came back under the threshold, so the compaction did work.
	rt.GateFor("a", "", "").Recovered()
	if !rt.GateFor("a", "", "").AllowAt() {
		t.Error("AllowAt() = false after the prompt recovered, want true: a turn that grows again must be able to compact again")
	}
}

// TestProgressGateStaysClosedWhileCompactionCannotHelp pins the case the gate
// exists for: a retained tail that already exceeds the threshold, where the
// prompt never recovers and every further compaction is a wasted model call.
func TestProgressGateStaysClosedWhileCompactionCannotHelp(t *testing.T) {
	t.Parallel()

	rt := New(&compaction.Config{TokenThreshold: 1000, EventRetentionSize: 2}, nil)
	rt.GateFor("a", "", "").RecordAt(5000)

	for _, tokens := range []int{4900, 5200, 12000} {
		if rt.GateFor("a", "", "").AllowAt() {
			t.Errorf("AllowAt() = true at %d tokens, want false while the prompt has never come back under the threshold", tokens)
		}
	}
}

// TestProgressGateRecordAtKeepsAZeroCountDistinct pins that a compaction
// recorded at a zero prompt size still closes the gate, rather than reading as
// "nothing recorded yet".
func TestProgressGateRecordAtKeepsAZeroCountDistinct(t *testing.T) {
	t.Parallel()

	rt := New(&compaction.Config{TokenThreshold: 1000, EventRetentionSize: 2}, nil)
	rt.GateFor("a", "", "").RecordAt(0)
	if rt.GateFor("a", "", "").AllowAt() {
		t.Error("AllowAt() = true after RecordAt(0), want false")
	}
}

// TestGateIsScopedPerAgent pins that one agent's compaction does not suppress
// another's inside the same invocation.
//
// One invocation can run several agents and they do not share a prompt: a loop
// agent alternating a large-context worker with a small-context critic is two
// prompt sizes, and parallel sub-agents are as many as there are children. A
// single marker for all of them let one agent's compaction close the gate for
// every sibling, and let every parallel sibling read it as open before any of
// them closed it.
func TestGateIsScopedPerAgent(t *testing.T) {
	t.Parallel()

	rt := New(&compaction.Config{TokenThreshold: 1000, EventRetentionSize: 2}, nil)
	worker, critic := rt.GateFor("worker", "root", ""), rt.GateFor("critic", "root", "")

	if !worker.AllowAt() || !critic.AllowAt() {
		t.Fatal("both agents should start allowed")
	}
	worker.RecordAt(2000)
	if worker.AllowAt() {
		t.Error("the worker compacted, so it should be gated")
	}
	if !critic.AllowAt() {
		t.Error("the critic did not compact, so the worker's compaction must not gate it")
	}

	// Failures gate that agent alone, after a small budget rather than on the
	// first one: a turn long enough to need compaction is long enough for a
	// provider to blip once, and retrying without limit costs a model call
	// before every model call.
	for range maxFailuresPerInvocation - 1 {
		critic.Failed()
		if !critic.AllowAt() {
			t.Fatal("the critic gave up before its retry budget was spent")
		}
	}
	critic.Failed()
	if critic.AllowAt() {
		t.Error("the critic spent its retry budget and should stop attempting this invocation")
	}
	// And Recovered does not undo it: the prompt never dropped, so nothing
	// reports recovery.
	critic.Recovered()
	if critic.AllowAt() {
		t.Error("Recovered reopened a gate closed by spent retries, which the prompt size cannot justify")
	}
	// A third agent, which has neither compacted nor failed, is untouched by
	// any of it. Asserting through the worker cannot express this: it recorded
	// a compaction above, so AllowAt is false for it on its own account and the
	// assertion would pass whether or not the counters were shared.
	bystander := rt.GateFor("bystander", "root", "")
	if !bystander.AllowAt() {
		t.Error("an agent that has neither compacted nor failed was gated by another agent's failures")
	}
}

func TestRuntimeNestedConfigAndProvenance(t *testing.T) {
	t.Parallel()

	svc := session.InMemoryService()
	explicitSum := &stubSummarizer{name: "explicit"}
	defaultSum := &stubSummarizer{name: "default"}
	timeout := 45 * time.Second

	var nilRT *Runtime
	if nilRT.NestedConfig() != nil {
		t.Error("nilRT.NestedConfig() != nil, want nil")
	}
	if nilRT.SkipPostInvocation() {
		t.Error("nilRT.SkipPostInvocation() = true, want false")
	}
	if got := nilRT.DefaultSummarizerTimeout(); got != 0 {
		t.Errorf("nilRT.DefaultSummarizerTimeout() = %v, want 0", got)
	}

	nilCfgRT := NewRunnerRuntime(nil, true, svc, timeout)
	if nilCfgRT != nil {
		t.Errorf("NewRunnerRuntime(nil, ...) = %v, want nil", nilCfgRT)
	}

	orig := &compaction.Config{
		CompactionInterval: 2,
		OverlapSize:        1,
		TokenThreshold:     100,
		EventRetentionSize: 3,
		Summarizer:         explicitSum,
	}
	explicitRT := NewRunnerRuntime(orig, false, svc, timeout)
	if explicitRT.SkipPostInvocation() {
		t.Error("NewRunnerRuntime.SkipPostInvocation() = true, want false")
	}
	if got := explicitRT.DefaultSummarizerTimeout(); got != timeout {
		t.Errorf("NewRunnerRuntime.DefaultSummarizerTimeout() = %v, want %v", got, timeout)
	}
	nested := explicitRT.NestedConfig()
	if nested == nil {
		t.Fatal("explicitRT.NestedConfig() = nil, want non-nil")
	}
	if nested == orig {
		t.Fatal("NestedConfig() returned the same pointer as orig, want a fresh copy")
	}
	if nested.CompactionInterval != 0 || nested.OverlapSize != 0 {
		t.Errorf("NestedConfig() kept sliding window: interval=%d overlap=%d, want 0, 0", nested.CompactionInterval, nested.OverlapSize)
	}
	if nested.TokenThreshold != 100 || nested.EventRetentionSize != 3 {
		t.Errorf("NestedConfig() = %+v, want TokenThreshold=100 EventRetentionSize=3", nested)
	}
	if nested.Summarizer != explicitSum {
		t.Errorf("NestedConfig().Summarizer = %v, want explicitSum", nested.Summarizer)
	}
	if orig.CompactionInterval != 2 || orig.OverlapSize != 1 {
		t.Errorf("NestedConfig() mutated orig: %+v", orig)
	}

	resolvedDefault := &compaction.Config{
		CompactionInterval: 1,
		TokenThreshold:     200,
		EventRetentionSize: 1,
		Summarizer:         defaultSum,
	}
	defaultRT := NewRunnerRuntime(resolvedDefault, true, svc, timeout)
	nestedDefault := defaultRT.NestedConfig()
	if nestedDefault == nil {
		t.Fatal("defaultRT.NestedConfig() = nil, want non-nil")
	}
	if nestedDefault.Summarizer != nil {
		t.Errorf("defaultRT.NestedConfig().Summarizer = %v, want nil", nestedDefault.Summarizer)
	}
	if defaultRT.Config().Summarizer != defaultSum {
		t.Errorf("defaultRT.Config().Summarizer = %v, want defaultSum", defaultRT.Config().Summarizer)
	}

	disabledCases := []struct {
		name string
		cfg  *compaction.Config
	}{
		{name: "sliding_window_only", cfg: &compaction.Config{CompactionInterval: 1}},
		{name: "negative_threshold", cfg: &compaction.Config{TokenThreshold: -1, EventRetentionSize: 1}},
		{name: "negative_retention", cfg: &compaction.Config{TokenThreshold: 100, EventRetentionSize: -1}},
		{name: "zero_retention", cfg: &compaction.Config{TokenThreshold: 100, EventRetentionSize: 0}},
	}
	for _, tc := range disabledCases {
		t.Run(tc.name, func(t *testing.T) {
			rt := New(tc.cfg, svc)
			if got := rt.NestedConfig(); got != nil {
				t.Errorf("NestedConfig() = %+v, want nil", got)
			}
		})
	}
}

func TestNewNestedRuntimeAndSingleHopMark(t *testing.T) {
	t.Parallel()

	svc := session.InMemoryService()
	timeout := 30 * time.Second
	nestedCfg := &compaction.Config{TokenThreshold: 100, EventRetentionSize: 1}
	nestedRT := NewNestedRuntime(nestedCfg, svc, timeout)
	if !nestedRT.SkipPostInvocation() {
		t.Error("NewNestedRuntime.SkipPostInvocation() = false, want true")
	}
	if got := nestedRT.DefaultSummarizerTimeout(); got != timeout {
		t.Errorf("NewNestedRuntime.DefaultSummarizerTimeout() = %v, want %v", got, timeout)
	}
	if !nestedRT.defaultSummarizer {
		t.Error("NewNestedRuntime(Summarizer: nil).defaultSummarizer = false, want true")
	}
	if got := nestedRT.NestedConfig(); got == nil || got.Summarizer != nil || got.TokenThreshold != 100 {
		t.Errorf("2-level NestedConfig() = %+v, want TokenThreshold=100 Summarizer=nil", got)
	}

	explicitSum := &stubSummarizer{name: "explicit"}
	explicitNestedRT := NewNestedRuntime(&compaction.Config{TokenThreshold: 100, EventRetentionSize: 1, Summarizer: explicitSum}, svc, timeout)
	if explicitNestedRT.defaultSummarizer {
		t.Error("NewNestedRuntime(explicit).defaultSummarizer = true, want false")
	}
	if got := explicitNestedRT.NestedConfig(); got == nil || got.Summarizer != explicitSum {
		t.Errorf("2-level NestedConfig() with explicit summarizer = %+v, want explicitSum", got)
	}

	var nilCtx context.Context
	if gotCtx, gotCfg, ok := TakeNestedCompaction(nilCtx); gotCtx != nil || gotCfg != nil || ok {
		t.Errorf("TakeNestedCompaction(nil) = (%v, %v, %v), want (nil, nil, false)", gotCtx, gotCfg, ok)
	}
	base := context.Background()
	if gotCtx, gotCfg, ok := TakeNestedCompaction(base); gotCtx != base || gotCfg != nil || ok {
		t.Errorf("TakeNestedCompaction(unmarked) = (%v, %v, %v), want (base, nil, false)", gotCtx, gotCfg, ok)
	}

	markedNil := WithNestedCompaction(base, nil)
	clearedNil, gotCfg, ok := TakeNestedCompaction(markedNil)
	if !ok || gotCfg != nil {
		t.Fatalf("TakeNestedCompaction(markedNil) = (%v, %v), want (nil, true)", gotCfg, ok)
	}
	if _, gotCfg2, ok2 := TakeNestedCompaction(clearedNil); ok2 || gotCfg2 != nil {
		t.Errorf("second TakeNestedCompaction(clearedNil) = (%v, %v), want (nil, false)", gotCfg2, ok2)
	}

	marked := WithNestedCompaction(base, nestedCfg)
	cleared, gotCfg, ok := TakeNestedCompaction(marked)
	if !ok || gotCfg != nestedCfg {
		t.Fatalf("TakeNestedCompaction(marked) = (%v, %v), want (%v, true)", gotCfg, ok, nestedCfg)
	}
	if _, gotCfg2, ok2 := TakeNestedCompaction(cleared); ok2 || gotCfg2 != nil {
		t.Errorf("second TakeNestedCompaction(cleared) = (%v, %v), want (nil, false)", gotCfg2, ok2)
	}
	nestedCfg2 := &compaction.Config{TokenThreshold: 250, EventRetentionSize: 2}
	reMarked := WithNestedCompaction(cleared, nestedCfg2)
	cleared2, gotCfg3, ok3 := TakeNestedCompaction(reMarked)
	if !ok3 || gotCfg3 != nestedCfg2 {
		t.Fatalf("TakeNestedCompaction(reMarked) = (%v, %v), want (%v, true)", gotCfg3, ok3, nestedCfg2)
	}
	if _, _, ok4 := TakeNestedCompaction(cleared2); ok4 {
		t.Error("TakeNestedCompaction(cleared2) = true, want false")
	}
}
