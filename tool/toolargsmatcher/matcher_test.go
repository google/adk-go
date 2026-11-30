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

package toolargsmatcher_test

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/tool/toolargsmatcher"
)

type (
	definedBool   bool
	definedInt    int
	definedString string
)

func TestValuesEqual(t *testing.T) {
	tests := []struct {
		name             string
		expected, actual any
		want             bool
	}{
		{"int and float", 1, 1.0, true},
		{"int8 and float", int8(1), 1.0, true},
		{"int16 and float", int16(1), 1.0, true},
		{"int32 and float", int32(1), 1.0, true},
		{"int64 and float", int64(1), 1.0, true},
		{"uint and float", uint(1), 1.0, true},
		{"uint8 and float", uint8(1), 1.0, true},
		{"uint16 and float", uint16(1), 1.0, true},
		{"uint32 and float", uint32(1), 1.0, true},
		{"uint64 and float", uint64(1), 1.0, true},
		{"float32 and float64", float32(1.5), 1.5, true},
		{"json.Number and int", json.Number("1.0"), 1, true},
		{"json.Number decimal and float64", json.Number("0.1"), 0.1, true},
		{"json.Number price and float64", json.Number("19.99"), 19.99, true},
		{"json.Number large int", json.Number("9007199254740993"), int64(9007199254740993), true},
		{"json.Number large int vs float64", json.Number("9007199254740993"), 9007199254740992.0, false},
		{"invalid json.Number vs zero", json.Number("abc"), 0, false},
		{"invalid json.Number vs string", json.Number("abc"), "abc", false},
		{"invalid json.Number vs itself", json.Number("abc"), json.Number("abc"), false},
		{"defined bool", definedBool(true), true, true},
		{"defined int", definedInt(5), 5.0, true},
		{"time.Duration and int", time.Duration(5), 5, true},
		{"defined string", definedString("a"), "a", true},
		{"defined string slice", []definedString{"a"}, []string{"a"}, true},
		{"nil and nil", nil, nil, true},
		{"strings", "a", "a", true},
		{"slices", []any{1.0, "b"}, []any{1, "b"}, true},
		{"maps", map[string]any{"a": 1}, map[string]any{"a": 1.0}, true},
		{"typed slice", []string{"a"}, []any{"a"}, true},
		{"typed map", map[string]string{"a": "b"}, map[string]any{"a": "b"}, true},
		{"infinities", math.Inf(1), math.Inf(1), true},
		{"nil and zero", nil, 0, false},
		{"NaN", math.NaN(), math.NaN(), false},
		{"case differs", "a", "A", false},
		{"slice lengths", []any{1}, []any{1, 2}, false},
		{"slice vs scalar", []any{1}, 5, false},
		{"slice vs string", []any{97}, "a", false},
		{"missing key is not nil", map[string]any{"a": nil}, map[string]any{"b": nil}, false},
		{"typed map missing key", map[string]string{"a": "x"}, map[string]string{"b": "x"}, false},
		{"map lengths", map[string]any{"a": 1}, map[string]any{"a": 1, "b": 2}, false},
		{"string-keyed map vs int-keyed map", map[string]any{"1": 1}, map[int]any{1: 1}, false},
		{"large integer", int64(9007199254740993), 9007199254740992.0, false},
		{"slice elements differ", []any{1, 2}, []any{1, 3}, false},
		{"typed slice elements differ", []int{1, 2}, []int{1, 3}, false},
		{"struct", struct{}{}, struct{}{}, false},
		{"int-keyed map", map[int]any{1: 1}, map[int]any{1: 1}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := toolargsmatcher.ValuesEqual(tt.expected, tt.actual); got != tt.want {
				t.Errorf("ValuesEqual(%v, %v) = %v, want %v", tt.expected, tt.actual, got, tt.want)
			}
		})
	}
}

func TestValuesEqual_BooleanDoesNotEqualNumber(t *testing.T) {
	matchers := []toolargsmatcher.ArgMatcher{toolargsmatcher.Exact(), toolargsmatcher.Casefold(), toolargsmatcher.Contains()}
	pairs := [][2]any{{true, 1}, {1, true}, {false, 0.0}}
	for _, p := range pairs {
		if toolargsmatcher.ValuesEqual(p[0], p[1]) {
			t.Errorf("ValuesEqual(%v, %v) = true, want false", p[0], p[1])
		}
		for _, m := range matchers {
			got, err := m.Match(t.Context(), "tool", "arg", p[0], p[1])
			if err != nil {
				t.Fatalf("%s.Match() error = %v", m.Type(), err)
			}
			if want := (toolargsmatcher.MatchResult{}); got != want {
				t.Errorf("%s.Match(%v, %v) = %+v, want %+v", m.Type(), p[0], p[1], got, want)
			}
		}
	}
	got, err := toolargsmatcher.Exact().Match(t.Context(), "tool", "arg", true, true)
	if err != nil || got != (toolargsmatcher.MatchResult{Matched: true, Score: 1}) {
		t.Errorf("Exact().Match(true, true) = %+v, %v; want a match with score 1", got, err)
	}
}

func matchesWith(t *testing.T, m toolargsmatcher.ArgMatcher, expected, actual any) bool {
	t.Helper()
	got, err := m.Match(t.Context(), "tool", "arg", expected, actual)
	if err != nil {
		t.Fatalf("%s.Match(%v, %v) error = %v", m.Type(), expected, actual, err)
	}
	wantScore := 0.0
	if got.Matched {
		wantScore = 1.0
	}
	if got.Score != wantScore {
		t.Errorf("%s.Match(%v, %v).Score = %v, want %v", m.Type(), expected, actual, got.Score, wantScore)
	}
	return got.Matched
}

func TestCasefold_FullFoldingAndTrimmedWhitespace(t *testing.T) {
	tests := []struct {
		expected, actual any
		want             bool
	}{
		{"  Hello ", "hello", true},
		{"Straße", "STRASSE", true},
		{"ᏣᎳᎩ", "ꮳꮃꭹ", true},
		{"Ꮳꮃꭹ", "ꮳꮃꭹ", true},
		{"\xff", "\xfe", false},
		{"\xff", "\ufffd", false},
		{"\xffᏣ", "\xffꮳ", true},
		{"\xffᏣ", "\xfeꮳ", false},
		{"\x1chello\x1f", "hello", true},
		{"\u00a0a\u3000", "A", true},
		{definedString("  Hello "), "hello", true},
		{1, 1.0, true},
		{"a", "b", false},
		{"x", 1, false},
		{"ǰ", "j", false},
	}
	for _, tt := range tests {
		if got := matchesWith(t, toolargsmatcher.Casefold(), tt.expected, tt.actual); got != tt.want {
			t.Errorf("Casefold().Match(%q, %q).Matched = %v, want %v", tt.expected, tt.actual, got, tt.want)
		}
	}
}

func TestNumeric_Match(t *testing.T) {
	half, err := toolargsmatcher.NewNumeric(0.5)
	if err != nil {
		t.Fatal(err)
	}
	zero, err := toolargsmatcher.NewNumeric(0)
	if err != nil {
		t.Fatal(err)
	}
	inf, err := toolargsmatcher.NewNumeric(math.Inf(1))
	if err != nil {
		t.Fatal(err)
	}
	pow53, err := toolargsmatcher.NewNumeric(float64(1 << 53))
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name             string
		m                toolargsmatcher.ArgMatcher
		expected, actual any
		want             bool
	}{
		{"within tolerance", half, 1, 1.5, true},
		{"outside tolerance", half, 1, 1.6, false},
		{"int64", half, 1, int64(1), true},
		{"defined int", half, definedInt(1), 1.4, true},
		{"zero tolerance", zero, 1, 1.0, true},
		{"zero tolerance json.Number decimal", zero, json.Number("0.1"), 0.1, true},
		{"zero tolerance large int differs by one", zero, int64(1<<53 + 1), int64(1 << 53), false},
		{"exact diff exceeds float64 tolerance", pow53, int64(1<<53 + 1), int64(0), false},
		{"exact diff equals float64 tolerance", pow53, int64(1 << 53), int64(0), true},
		{"booleans", half, true, true, false},
		{"strings", half, "1", "1", false},
		{"nil", half, 1, nil, false},
		{"NaN", half, math.NaN(), math.NaN(), false},
		{"infinite tolerance", inf, 1, 1e300, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := matchesWith(t, tt.m, tt.expected, tt.actual); got != tt.want {
				t.Errorf("Match(%v, %v).Matched = %v, want %v", tt.expected, tt.actual, got, tt.want)
			}
		})
	}
}

func TestNewNumeric_RejectsInvalidTolerance(t *testing.T) {
	for _, tol := range []float64{-0.1, math.NaN()} {
		m, err := toolargsmatcher.NewNumeric(tol)
		if !errors.Is(err, toolargsmatcher.ErrInvalidConfig) || m != nil {
			t.Errorf("NewNumeric(%v) = %v, %v; want nil, ErrInvalidConfig", tol, m, err)
		}
	}
	if _, err := toolargsmatcher.NewNumeric(0); err != nil {
		t.Errorf("NewNumeric(0) error = %v", err)
	}
}

func TestContains_SubstringAndEqualityFallback(t *testing.T) {
	tests := []struct {
		expected, actual any
		want             bool
	}{
		{"york", "new york city", true},
		{definedString("york"), "new york city", true},
		{"", "abc", true},
		{1, 1.0, true},
		{"New", "new york", false},
		{"abc", "ab", false},
		{1, "1", false},
		{"a", []any{"a"}, false},
	}
	for _, tt := range tests {
		if got := matchesWith(t, toolargsmatcher.Contains(), tt.expected, tt.actual); got != tt.want {
			t.Errorf("Contains().Match(%v, %v).Matched = %v, want %v", tt.expected, tt.actual, got, tt.want)
		}
	}
}

func TestToolArgsMatcher_ZeroValueIsExactAndAllowsExtraArgs(t *testing.T) {
	var m toolargsmatcher.ToolArgsMatcher
	got, err := m.Match(t.Context(), "tool", map[string]any{"a": 1}, map[string]any{"a": 1.0, "b": 2}, false)
	if err != nil {
		t.Fatal(err)
	}
	want := toolargsmatcher.ToolMatchResult{Matched: true, Score: 1, PerArg: map[string]toolargsmatcher.MatchResult{"a": {Matched: true, Score: 1}}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Match() mismatch (-want +got):\n%s", diff)
	}
}

func TestToolArgsMatcher_MissingArgumentNeverMatches(t *testing.T) {
	missing := toolargsmatcher.MatchResult{Matched: false, Score: 0, Reason: "The argument is missing from the call."}
	m := toolargsmatcher.ToolArgsMatcher{}
	got, err := m.Match(t.Context(), "tool", map[string]any{"a": 1, "b": 2}, map[string]any{"a": 1}, false)
	if err != nil {
		t.Fatal(err)
	}
	want := toolargsmatcher.ToolMatchResult{Matched: false, Score: 0.5, PerArg: map[string]toolargsmatcher.MatchResult{"a": {Matched: true, Score: 1}, "b": missing}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Match() mismatch (-want +got):\n%s", diff)
	}

	ignoring := toolargsmatcher.ToolArgsMatcher{PerArgMatchers: map[string]toolargsmatcher.ArgMatcher{"b": toolargsmatcher.Ignore()}}
	got, err = ignoring.Match(t.Context(), "tool", map[string]any{"b": 2}, map[string]any{}, false)
	if err != nil || got.Matched || got.PerArg["b"] != missing {
		t.Errorf("Match() with Ignore on a missing argument = %+v, %v; want a mismatch", got, err)
	}
	got, err = ignoring.Match(t.Context(), "tool", map[string]any{"b": 2}, map[string]any{"b": nil}, false)
	if err != nil || !got.Matched {
		t.Errorf("Match() with Ignore on a present nil = %+v, %v; want a match", got, err)
	}
}

func TestToolArgsMatcher_PerArgMatcherOverridesDefault(t *testing.T) {
	numeric, err := toolargsmatcher.NewNumeric(0.5)
	if err != nil {
		t.Fatal(err)
	}
	m := toolargsmatcher.ToolArgsMatcher{
		DefaultMatcher: toolargsmatcher.Casefold(),
		PerArgMatchers: map[string]toolargsmatcher.ArgMatcher{"n": numeric},
	}
	expected := map[string]any{"s": "A", "n": 1}
	got, err := m.Match(t.Context(), "tool", expected, map[string]any{"s": "a", "n": 1.4}, false)
	if err != nil || !got.Matched || got.Score != 1 {
		t.Errorf("Match(n=1.4) = %+v, %v; want a match with score 1", got, err)
	}
	got, err = m.Match(t.Context(), "tool", expected, map[string]any{"s": "a", "n": 1.6}, false)
	if err != nil || got.Matched || got.Score != 0.5 {
		t.Errorf("Match(n=1.6) = %+v, %v; want a mismatch with score 0.5", got, err)
	}
}

type funcMatcher struct {
	deterministic bool
	fn            func(ctx context.Context, toolName, argName string, expected, actual any) (toolargsmatcher.MatchResult, error)
}

func (funcMatcher) Type() string            { return "func" }
func (m funcMatcher) IsDeterministic() bool { return m.deterministic }
func (m funcMatcher) Match(ctx context.Context, toolName, argName string, expected, actual any) (toolargsmatcher.MatchResult, error) {
	return m.fn(ctx, toolName, argName, expected, actual)
}

func TestToolArgsMatcher_DisallowExtraArgs(t *testing.T) {
	var calls atomic.Int32
	nonDet := funcMatcher{
		deterministic: false,
		fn: func(context.Context, string, string, any, any) (toolargsmatcher.MatchResult, error) {
			calls.Add(1)
			return toolargsmatcher.NewMatchResult(true, ""), nil
		},
	}
	strict := toolargsmatcher.ToolArgsMatcher{DisallowExtraArgs: true}
	got, err := strict.Match(t.Context(), "tool", map[string]any{"a": 1}, map[string]any{"a": 1, "b": 2}, false)
	if err != nil || got.Matched || got.Score != 1 {
		t.Errorf("Match() with an extra argument = %+v, %v; want a mismatch with score 1", got, err)
	}

	strictNonDet := toolargsmatcher.ToolArgsMatcher{DisallowExtraArgs: true, PerArgMatchers: map[string]toolargsmatcher.ArgMatcher{"a": nonDet}}
	got, err = strictNonDet.Match(t.Context(), "tool", map[string]any{"a": "x"}, map[string]any{"a": "y", "b": 2}, true)
	if err != nil || got.Matched || len(got.PerArg) != 0 || got.Score != 0 {
		t.Errorf("Match() short-circuited = %+v, %v; want a mismatch, no per-arg results, score 0", got, err)
	}
	if calls.Load() != 0 {
		t.Errorf("non-deterministic calls = %d, want 0", calls.Load())
	}

	got, err = strict.Match(t.Context(), "tool", map[string]any{}, map[string]any{"x": 1}, false)
	if err != nil || got.Matched || got.Score != 1 {
		t.Errorf("Match() of empty expected with extra argument = %+v, %v; want a mismatch with score 1", got, err)
	}
	var lax toolargsmatcher.ToolArgsMatcher
	got, err = lax.Match(t.Context(), "tool", map[string]any{}, map[string]any{"x": 1}, false)
	if err != nil || !got.Matched {
		t.Errorf("Match() of empty expected allowing extras = %+v, %v; want a match", got, err)
	}
}

func TestToolArgsMatcher_WithoutShortCircuitRunsNonDeterministicAfterDeterministicMiss(t *testing.T) {
	var calls atomic.Int32
	nonDet := funcMatcher{
		deterministic: false,
		fn: func(context.Context, string, string, any, any) (toolargsmatcher.MatchResult, error) {
			calls.Add(1)
			return toolargsmatcher.NewMatchResult(true, ""), nil
		},
	}
	m := toolargsmatcher.ToolArgsMatcher{PerArgMatchers: map[string]toolargsmatcher.ArgMatcher{"query": nonDet}}
	got, err := m.Match(t.Context(), "tool", map[string]any{"limit": 10, "query": "NYC"}, map[string]any{"limit": 5, "query": "New York"}, false)
	if err != nil {
		t.Fatal(err)
	}
	if got.Matched || got.PerArg["limit"].Matched || !got.PerArg["query"].Matched || got.Score != 0.5 {
		t.Errorf("Match() = %+v; want limit mismatched, query matched, score 0.5", got)
	}
	if calls.Load() != 1 {
		t.Errorf("non-deterministic calls = %d, want 1", calls.Load())
	}

	got, err = m.Match(t.Context(), "tool", map[string]any{"limit": 10, "query": "NYC"}, map[string]any{"limit": 5, "query": "New York"}, true)
	if err != nil {
		t.Fatal(err)
	}
	if got.Matched || got.PerArg["limit"].Matched || len(got.PerArg) != 1 || got.Score != 0 {
		t.Errorf("Match(shortCircuit=true) = %+v; want only limit mismatched and score 0", got)
	}
	if calls.Load() != 1 {
		t.Errorf("non-deterministic calls after short-circuit = %d, want 1", calls.Load())
	}
}

func TestToolArgsMatcher_MatcherErrorCancelsSiblings(t *testing.T) {
	errBoom := errors.New("boom")
	block := make(chan struct{})
	var calls, canceled, exited atomic.Int32
	nonDet := funcMatcher{
		deterministic: false,
		fn: func(ctx context.Context, _, argName string, _, _ any) (toolargsmatcher.MatchResult, error) {
			calls.Add(1)
			defer exited.Add(1)
			if argName == "a" {
				return toolargsmatcher.MatchResult{}, errBoom
			}
			select {
			case <-ctx.Done():
				canceled.Add(1)
				return toolargsmatcher.MatchResult{}, ctx.Err()
			case <-block:
				return toolargsmatcher.NewMatchResult(true, ""), nil
			}
		},
	}
	m := toolargsmatcher.ToolArgsMatcher{DefaultMatcher: nonDet}
	done := make(chan struct{})
	var got toolargsmatcher.ToolMatchResult
	var err error
	go func() {
		defer close(done)
		got, err = m.Match(t.Context(), "tool", map[string]any{"a": "x", "b": "x"}, map[string]any{"a": "y", "b": "y"}, false)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		close(block)
		t.Fatal("Match() did not return after a sibling failed")
	}
	if !errors.Is(err, errBoom) || got.PerArg != nil || got.Matched {
		t.Errorf("Match() = %+v, %v; want zero result and errBoom", got, err)
	}
	if calls.Load() != 2 || canceled.Load() != 1 || exited.Load() != 2 {
		t.Errorf("calls, canceled, exited = %d, %d, %d; want 2, 1, 2", calls.Load(), canceled.Load(), exited.Load())
	}
}

func TestToolArgsMatcher_NilPerArgMatcherIsInvalid(t *testing.T) {
	m := toolargsmatcher.ToolArgsMatcher{PerArgMatchers: map[string]toolargsmatcher.ArgMatcher{"unused": nil}}
	if err := m.Validate(); !errors.Is(err, toolargsmatcher.ErrInvalidConfig) {
		t.Errorf("Validate() = %v, want ErrInvalidConfig", err)
	}
	for _, expected := range []map[string]any{{"a": 1}, {"unused": 1}} {
		got, err := m.Match(t.Context(), "tool", expected, map[string]any{"a": 1, "unused": 1}, false)
		if !errors.Is(err, toolargsmatcher.ErrInvalidConfig) || got.Matched || got.PerArg != nil {
			t.Errorf("Match(%v) = %+v, %v; want zero result and ErrInvalidConfig", expected, got, err)
		}
	}
	var nilMatcher *toolargsmatcher.ToolArgsMatcher
	if err := nilMatcher.Validate(); !errors.Is(err, toolargsmatcher.ErrInvalidConfig) {
		t.Errorf("nil Validate() = %v, want ErrInvalidConfig", err)
	}
}

type scoreMatcher struct{ result toolargsmatcher.MatchResult }

func (scoreMatcher) Type() string          { return "score" }
func (scoreMatcher) IsDeterministic() bool { return true }
func (m scoreMatcher) Match(context.Context, string, string, any, any) (toolargsmatcher.MatchResult, error) {
	return m.result, nil
}

func TestToolArgsMatcher_KeepsMatcherScoreAndReason(t *testing.T) {
	r := toolargsmatcher.MatchResult{Matched: true, Score: 0.25, Reason: "r"}
	m := toolargsmatcher.ToolArgsMatcher{DefaultMatcher: scoreMatcher{r}}
	got, err := m.Match(t.Context(), "tool", map[string]any{"a": 1}, map[string]any{"a": 1}, false)
	if err != nil || got.PerArg["a"] != r || got.Score != 0.25 {
		t.Errorf("Match() = %+v, %v; want per-arg %+v and score 0.25", got, err, r)
	}
	for _, score := range []float64{-0.1, 1.5, math.NaN()} {
		bad := toolargsmatcher.ToolArgsMatcher{DefaultMatcher: scoreMatcher{toolargsmatcher.MatchResult{Matched: true, Score: score}}}
		if _, err := bad.Match(t.Context(), "tool", map[string]any{"a": 1}, map[string]any{"a": 1}, false); !errors.Is(err, toolargsmatcher.ErrInvalidConfig) {
			t.Errorf("Match() with score %v error = %v, want ErrInvalidConfig", score, err)
		}
		concurrent := toolargsmatcher.ToolArgsMatcher{DefaultMatcher: nonDeterministicScoreMatcher{scoreMatcher{toolargsmatcher.MatchResult{Matched: true, Score: score}}}}
		if _, err := concurrent.Match(t.Context(), "tool", map[string]any{"a": 1}, map[string]any{"a": 1}, false); !errors.Is(err, toolargsmatcher.ErrInvalidConfig) {
			t.Errorf("Match() with non-deterministic score %v error = %v, want ErrInvalidConfig", score, err)
		}
	}
}

// nonDeterministicScoreMatcher returns a fixed result from the concurrent
// comparison path.
type nonDeterministicScoreMatcher struct{ scoreMatcher }

func (nonDeterministicScoreMatcher) IsDeterministic() bool { return false }

func TestNewMatchResult(t *testing.T) {
	if got, want := toolargsmatcher.NewMatchResult(true, "r"), (toolargsmatcher.MatchResult{Matched: true, Score: 1, Reason: "r"}); got != want {
		t.Errorf("NewMatchResult(true) = %+v, want %+v", got, want)
	}
	if got, want := toolargsmatcher.NewMatchResult(false, ""), (toolargsmatcher.MatchResult{}); got != want {
		t.Errorf("NewMatchResult(false) = %+v, want %+v", got, want)
	}
}

func TestToolArgsMatcher_DeterministicErrorPropagates(t *testing.T) {
	errBoom := errors.New("boom")
	m := toolargsmatcher.ToolArgsMatcher{
		DefaultMatcher: funcMatcher{
			deterministic: true,
			fn: func(context.Context, string, string, any, any) (toolargsmatcher.MatchResult, error) {
				return toolargsmatcher.MatchResult{}, errBoom
			},
		},
	}
	got, err := m.Match(t.Context(), "tool", map[string]any{"a": 1}, map[string]any{"a": 1}, false)
	if !errors.Is(err, errBoom) || got.Matched || got.PerArg != nil {
		t.Errorf("Match() = %+v, %v; want zero result and errBoom", got, err)
	}
}

func TestToolArgsMatcher_ScoreIsDeterministicAcrossRuns(t *testing.T) {
	scores := map[string]float64{"a": 0.1, "b": 0.2, "c": 0.3}
	m := toolargsmatcher.ToolArgsMatcher{
		DefaultMatcher: funcMatcher{
			deterministic: true,
			fn: func(_ context.Context, _, argName string, _, _ any) (toolargsmatcher.MatchResult, error) {
				return toolargsmatcher.MatchResult{Matched: true, Score: scores[argName]}, nil
			},
		},
	}
	args := map[string]any{"a": 1, "b": 1, "c": 1}
	first, err := m.Match(t.Context(), "tool", args, args, false)
	if err != nil {
		t.Fatal(err)
	}
	for range 200 {
		got, err := m.Match(t.Context(), "tool", args, args, false)
		if err != nil {
			t.Fatal(err)
		}
		if got.Score != first.Score {
			t.Fatalf("Match().Score varied across identical calls: got %.17g, want %.17g", got.Score, first.Score)
		}
	}
}

func TestValuesEqual_SelfReferentialValues(t *testing.T) {
	a := make([]any, 1)
	a[0] = a
	b := make([]any, 1)
	b[0] = b
	if !toolargsmatcher.ValuesEqual(a, b) {
		t.Errorf("ValuesEqual(cyclic slice a, cyclic slice b) = false, want true")
	}

	c := []any{nil, 1}
	c[0] = c
	d := []any{nil, 2}
	d[0] = d
	if toolargsmatcher.ValuesEqual(c, d) {
		t.Errorf("ValuesEqual(cyclic slice c, different cyclic slice d) = true, want false")
	}

	m1 := map[string]any{}
	m1["self"] = m1
	m2 := map[string]any{}
	m2["self"] = m2
	if !toolargsmatcher.ValuesEqual(m1, m2) {
		t.Errorf("ValuesEqual(cyclic map m1, cyclic map m2) = false, want true")
	}

	type node map[string]any
	n1 := node{}
	n1["self"] = n1
	if !toolargsmatcher.ValuesEqual(n1, m2) {
		t.Errorf("ValuesEqual(cyclic typed map n1, cyclic map m2) = false, want true")
	}

	s := make([]any, 1)
	arr := [1]any{s}
	s[0] = arr
	if !toolargsmatcher.ValuesEqual(arr, s) {
		t.Errorf("ValuesEqual(out-of-phase array, cyclic slice) = false, want true")
	}
	if !toolargsmatcher.ValuesEqual(s, arr) {
		t.Errorf("ValuesEqual(cyclic slice, out-of-phase array) = false, want true")
	}

	sDiff := make([]any, 2)
	arrDiff := [2]any{sDiff, 1}
	sDiff[0] = arrDiff
	sDiff[1] = 2
	if toolargsmatcher.ValuesEqual(arrDiff, sDiff) {
		t.Errorf("ValuesEqual(unequal out-of-phase array, cyclic slice) = true, want false")
	}

	var grid [1][2]any
	grid[0] = [2]any{[2]any{"A", "B"}, "C"}
	sOuter := grid[:]
	sInner := grid[0][:]
	rhs := []any{[2]any{[2]any{"A", "B"}, "C"}, "C"}
	if toolargsmatcher.ValuesEqual([]any{sOuter, sInner}, []any{rhs[:1], rhs}) {
		t.Errorf("ValuesEqual(aliased backing slices of different types) = true, want false")
	}
}

func TestToolArgsMatcher_NonDeterministicPanicReturnsErrorAndCancelsSiblings(t *testing.T) {
	block := make(chan struct{})
	var canceled, exited atomic.Int32
	nonDet := funcMatcher{
		deterministic: false,
		fn: func(ctx context.Context, _, argName string, _, _ any) (toolargsmatcher.MatchResult, error) {
			defer exited.Add(1)
			if argName == "a" {
				panic("matcher crashed")
			}
			select {
			case <-ctx.Done():
				canceled.Add(1)
				return toolargsmatcher.MatchResult{}, ctx.Err()
			case <-block:
				return toolargsmatcher.NewMatchResult(true, ""), nil
			}
		},
	}
	m := toolargsmatcher.ToolArgsMatcher{DefaultMatcher: nonDet}
	done := make(chan struct{})
	var got toolargsmatcher.ToolMatchResult
	var err error
	go func() {
		defer close(done)
		got, err = m.Match(t.Context(), "tool", map[string]any{"a": "x", "b": "x"}, map[string]any{"a": "y", "b": "y"}, false)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		close(block)
		t.Fatal("Match() did not return after a sibling panicked")
	}
	if err == nil || got.PerArg != nil || got.Matched {
		t.Errorf("Match() = %+v, %v; want zero result and non-nil error", got, err)
	}
	if canceled.Load() != 1 || exited.Load() != 2 {
		t.Errorf("canceled, exited = %d, %d; want 1, 2", canceled.Load(), exited.Load())
	}
}
