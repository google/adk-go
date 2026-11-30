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

package toolargsmatcher

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/big"
	"reflect"
	"slices"
	"strings"
	"sync"
	"unicode"

	"golang.org/x/text/cases"
)

// ErrInvalidConfig reports an invalid matcher configuration: a bad config
// field, an unknown matcher type, a rejected registration, or a matcher that
// returned a score outside [0, 1].
//
// EXPERIMENTAL: ErrInvalidConfig is experimental; its API and behavior may change or be removed in a later version.
var ErrInvalidConfig = errors.New("invalid tool args matcher config")

// MatchResult is the outcome of comparing one expected argument value with
// one actual value. The zero value is a mismatch with score 0.
//
// EXPERIMENTAL: MatchResult is experimental; its API and behavior may change or be removed in a later version.
type MatchResult struct {
	// Matched reports whether the actual value satisfied the expected value.
	Matched bool `json:"matched"`
	// Score is how well the actual value matches, from 0.0 to 1.0. The
	// built-in deterministic matchers set 1.0 for a match and 0.0 otherwise.
	Score float64 `json:"score"`
	// Reason optionally explains the outcome.
	Reason string `json:"reason,omitempty"`
}

// NewMatchResult returns a MatchResult whose Score is 1.0 when matched is true
// and 0.0 otherwise.
//
// EXPERIMENTAL: NewMatchResult is experimental; its API and behavior may change or be removed in a later version.
func NewMatchResult(matched bool, reason string) MatchResult {
	r := MatchResult{Matched: matched, Reason: reason}
	if matched {
		r.Score = 1
	}
	return r
}

// ToolMatchResult is the outcome of comparing all expected arguments of a
// tool call.
//
// EXPERIMENTAL: ToolMatchResult is experimental; its API and behavior may change or be removed in a later version.
type ToolMatchResult struct {
	// Matched reports whether every expected argument was present and
	// matched, and, when DisallowExtraArgs is set, the call had no argument
	// that the expected map does not name.
	Matched bool `json:"matched"`
	// Score is the mean Score of the entries of PerArg. It is 1.0 when
	// nothing was expected, and 0.0 when something was expected but every
	// comparison was skipped by shortCircuit.
	Score float64 `json:"score"`
	// PerArg holds the result for each compared argument. An argument whose
	// comparison shortCircuit skipped is absent.
	PerArg map[string]MatchResult `json:"perArg"`
}

// ArgMatcher compares one expected argument value with the actual value.
// Implementations must be safe for concurrent use.
//
// EXPERIMENTAL: ArgMatcher is experimental; its API and behavior may change or be removed in a later version.
type ArgMatcher interface {
	// Type returns the name that selects this matcher in config, such as
	// "exact" or "casefold".
	Type() string

	// IsDeterministic reports whether Match is a local computation that
	// returns the same result for the same input. A ToolArgsMatcher runs
	// deterministic matchers one at a time first and the others concurrently
	// afterwards. A matcher that calls a model or a remote service returns
	// false.
	IsDeterministic() bool

	// Match compares actual with the expected value of argument argName of
	// tool toolName. Either value may be any JSON-compatible Go value,
	// including nil. On success the Score must be in [0, 1]. On failure, such
	// as a model error or a canceled ctx, Match returns a non-nil error.
	// Match must not modify expected or actual.
	Match(ctx context.Context, toolName, argName string, expected, actual any) (MatchResult, error)
}

// ValuesEqual reports whether expected and actual are equal JSON-compatible
// values.
//
// Untyped nil equals only nil. A bool equals only a bool, so true never
// equals 1. Numbers of any Go integer or float type, and json.Number, compare
// by exact numeric value: 1 equals 1.0, +Inf equals +Inf, and NaN equals
// nothing. Strings compare byte for byte. Slices and arrays, including typed
// ones such as []string, compare element by element, and maps with string
// keys, including typed ones such as map[string]string, compare entry by
// entry; both must have equal lengths. Any other type, such as a struct or a
// pointer, never equals anything. ValuesEqual never panics.
//
// EXPERIMENTAL: ValuesEqual is experimental; its API and behavior may change or be removed in a later version.
func ValuesEqual(expected, actual any) bool {
	if expected == nil || actual == nil {
		return expected == nil && actual == nil
	}
	if eb, ok := expected.(bool); ok {
		ab, ok := actual.(bool)
		return ok && eb == ab
	}
	if en, ok := toNumber(expected); ok {
		an, ok := toNumber(actual)
		return ok && en.equal(an)
	}
	if es, ok := expected.(string); ok {
		as, ok := actual.(string)
		return ok && es == as
	}
	switch e := expected.(type) {
	case []any:
		if a, ok := actual.([]any); ok {
			return slices.EqualFunc(e, a, ValuesEqual)
		}
	case map[string]any:
		if a, ok := actual.(map[string]any); ok {
			return mapsEqual(e, a)
		}
	}
	return reflectEqual(reflect.ValueOf(expected), reflect.ValueOf(actual))
}

func mapsEqual(e, a map[string]any) bool {
	if len(e) != len(a) {
		return false
	}
	for k, ev := range e {
		av, ok := a[k]
		if !ok || !ValuesEqual(ev, av) {
			return false
		}
	}
	return true
}

// reflectEqual compares typed slices, arrays and string-keyed maps, such as
// []string or map[string]int, element by element.
func reflectEqual(e, a reflect.Value) bool {
	switch e.Kind() {
	case reflect.Slice, reflect.Array:
		if a.Kind() != reflect.Slice && a.Kind() != reflect.Array {
			return false
		}
		if e.Len() != a.Len() {
			return false
		}
		for i := range e.Len() {
			if !ValuesEqual(e.Index(i).Interface(), a.Index(i).Interface()) {
				return false
			}
		}
		return true
	case reflect.Map:
		if a.Kind() != reflect.Map || e.Type().Key().Kind() != reflect.String || a.Type().Key().Kind() != reflect.String {
			return false
		}
		if e.Len() != a.Len() {
			return false
		}
		iter := e.MapRange()
		for iter.Next() {
			av := a.MapIndex(reflect.ValueOf(iter.Key().String()).Convert(a.Type().Key()))
			if !av.IsValid() || !ValuesEqual(iter.Value().Interface(), av.Interface()) {
				return false
			}
		}
		return true
	}
	return false
}

// number is a numeric value: an exact rational, or an infinity or NaN.
type number struct {
	rat     *big.Rat
	special float64
}

func (n number) equal(o number) bool {
	if n.rat == nil || o.rat == nil {
		return n.rat == nil && o.rat == nil && n.special == o.special
	}
	return n.rat.Cmp(o.rat) == 0
}

func (n number) float() float64 {
	if n.rat == nil {
		return n.special
	}
	f, _ := n.rat.Float64()
	return f
}

// toNumber converts a Go integer, float or json.Number to a number. It
// reports false for every other type, booleans included.
func toNumber(v any) (number, bool) {
	switch x := v.(type) {
	case int:
		return number{rat: new(big.Rat).SetInt64(int64(x))}, true
	case int8:
		return number{rat: new(big.Rat).SetInt64(int64(x))}, true
	case int16:
		return number{rat: new(big.Rat).SetInt64(int64(x))}, true
	case int32:
		return number{rat: new(big.Rat).SetInt64(int64(x))}, true
	case int64:
		return number{rat: new(big.Rat).SetInt64(x)}, true
	case uint:
		return number{rat: new(big.Rat).SetUint64(uint64(x))}, true
	case uint8:
		return number{rat: new(big.Rat).SetUint64(uint64(x))}, true
	case uint16:
		return number{rat: new(big.Rat).SetUint64(uint64(x))}, true
	case uint32:
		return number{rat: new(big.Rat).SetUint64(uint64(x))}, true
	case uint64:
		return number{rat: new(big.Rat).SetUint64(x)}, true
	case float32:
		return floatNumber(float64(x)), true
	case float64:
		return floatNumber(x), true
	case json.Number:
		r, ok := new(big.Rat).SetString(string(x))
		if !ok {
			return number{}, false
		}
		return number{rat: r}, true
	}
	return number{}, false
}

func floatNumber(f float64) number {
	if math.IsInf(f, 0) || math.IsNaN(f) {
		return number{special: f}
	}
	return number{rat: new(big.Rat).SetFloat64(f)}
}

func isNaNNumber(n number) bool { return n.rat == nil && math.IsNaN(n.special) }

type exactMatcher struct{}

func (exactMatcher) Type() string          { return "exact" }
func (exactMatcher) IsDeterministic() bool { return true }
func (exactMatcher) Match(_ context.Context, _, _ string, expected, actual any) (MatchResult, error) {
	return NewMatchResult(ValuesEqual(expected, actual), ""), nil
}

type casefoldMatcher struct{}

func (casefoldMatcher) Type() string          { return "casefold" }
func (casefoldMatcher) IsDeterministic() bool { return true }
func (casefoldMatcher) Match(_ context.Context, _, _ string, expected, actual any) (MatchResult, error) {
	e, eok := expected.(string)
	a, aok := actual.(string)
	if eok && aok {
		return NewMatchResult(foldString(e) == foldString(a), ""), nil
	}
	return NewMatchResult(ValuesEqual(expected, actual), ""), nil
}

// foldString strips Unicode white space and the separators U+001C to U+001F
// from both ends of s and applies Unicode full case folding. A cases.Caser is
// stateful, so each call builds its own.
func foldString(s string) string {
	return cases.Fold().String(strings.TrimFunc(s, isSpaceOrSeparator))
}

func isSpaceOrSeparator(r rune) bool {
	return (r >= 0x1C && r <= 0x1F) || unicode.IsSpace(r)
}

type containsMatcher struct{}

func (containsMatcher) Type() string          { return "contains" }
func (containsMatcher) IsDeterministic() bool { return true }
func (containsMatcher) Match(_ context.Context, _, _ string, expected, actual any) (MatchResult, error) {
	e, eok := expected.(string)
	a, aok := actual.(string)
	if eok && aok {
		return NewMatchResult(strings.Contains(a, e), ""), nil
	}
	return NewMatchResult(ValuesEqual(expected, actual), ""), nil
}

type ignoreMatcher struct{}

func (ignoreMatcher) Type() string          { return "ignore" }
func (ignoreMatcher) IsDeterministic() bool { return true }
func (ignoreMatcher) Match(context.Context, string, string, any, any) (MatchResult, error) {
	return NewMatchResult(true, ""), nil
}

type numericMatcher struct{ tolerance float64 }

func (numericMatcher) Type() string          { return "numeric" }
func (numericMatcher) IsDeterministic() bool { return true }
func (m numericMatcher) Match(_ context.Context, _, _ string, expected, actual any) (MatchResult, error) {
	e, eok := toNumber(expected)
	a, aok := toNumber(actual)
	if !eok || !aok {
		return NewMatchResult(false, fmt.Sprintf("Both values must be numbers, got %T and %T.", expected, actual)), nil
	}
	if isNaNNumber(e) || isNaNNumber(a) {
		return NewMatchResult(false, ""), nil
	}
	if e.rat != nil && a.rat != nil {
		diff, _ := new(big.Rat).Abs(new(big.Rat).Sub(e.rat, a.rat)).Float64()
		return NewMatchResult(diff <= m.tolerance, ""), nil
	}
	return NewMatchResult(math.Abs(e.float()-a.float()) <= m.tolerance, ""), nil
}

// Exact returns the built-in "exact" matcher, which matches when
// [ValuesEqual] reports the values equal.
//
// EXPERIMENTAL: Exact is experimental; its API and behavior may change or be removed in a later version.
func Exact() ArgMatcher { return exactMatcher{} }

// Casefold returns the built-in "casefold" matcher. For two strings it strips
// Unicode white space and the separators U+001C to U+001F from both ends of
// each, and matches when they are equal under Unicode full case folding, so
// "Straße" matches "STRASSE". Other values are compared as by [Exact].
//
// EXPERIMENTAL: Casefold is experimental; its API and behavior may change or be removed in a later version.
func Casefold() ArgMatcher { return casefoldMatcher{} }

// Contains returns the built-in "contains" matcher, which matches two strings
// when the expected string occurs within the actual one. Other values are
// compared as by [Exact].
//
// EXPERIMENTAL: Contains is experimental; its API and behavior may change or be removed in a later version.
func Contains() ArgMatcher { return containsMatcher{} }

// Ignore returns the built-in "ignore" matcher, which matches any value of an
// argument that is present in the call.
//
// EXPERIMENTAL: Ignore is experimental; its API and behavior may change or be removed in a later version.
func Ignore() ArgMatcher { return ignoreMatcher{} }

// NewNumeric returns the built-in "numeric" matcher, which matches two numbers
// whose absolute difference is at most tolerance. Booleans, NaN and other
// non-numeric values never match. It returns an error wrapping
// [ErrInvalidConfig] when tolerance is negative or NaN.
//
// EXPERIMENTAL: NewNumeric is experimental; its API and behavior may change or be removed in a later version.
func NewNumeric(tolerance float64) (ArgMatcher, error) {
	if tolerance < 0 || math.IsNaN(tolerance) {
		return nil, fmt.Errorf("%w: numeric tolerance must be zero or more, got %v", ErrInvalidConfig, tolerance)
	}
	return numericMatcher{tolerance: tolerance}, nil
}

// ToolArgsMatcher compares the arguments of a tool call with expected
// arguments.
//
// The zero value is ready to use: it compares every expected argument with
// [Exact] and allows extra call arguments. A ToolArgsMatcher is safe for
// concurrent use as long as its fields are not modified.
//
// EXPERIMENTAL: ToolArgsMatcher is experimental; its API and behavior may change or be removed in a later version.
type ToolArgsMatcher struct {
	// DefaultMatcher compares the expected arguments that PerArgMatchers does
	// not name. Nil compares them with Exact.
	DefaultMatcher ArgMatcher
	// PerArgMatchers maps an argument name to the matcher that compares it,
	// overriding DefaultMatcher. A nil entry makes the ToolArgsMatcher
	// invalid, whether or not its argument is expected.
	PerArgMatchers map[string]ArgMatcher
	// DisallowExtraArgs makes a call that has an argument the expected map
	// does not name a mismatch. It affects Matched, and the Score only when
	// shortCircuit skips comparisons.
	DisallowExtraArgs bool
}

// Validate reports an error wrapping [ErrInvalidConfig] when m is nil or when
// PerArgMatchers has a nil entry.
//
// EXPERIMENTAL: ToolArgsMatcher.Validate is experimental; its API and behavior may change or be removed in a later version.
func (m *ToolArgsMatcher) Validate() error {
	if m == nil {
		return fmt.Errorf("%w: nil ToolArgsMatcher", ErrInvalidConfig)
	}
	for name, am := range m.PerArgMatchers {
		if am == nil {
			return fmt.Errorf("%w: PerArgMatchers[%q] is nil", ErrInvalidConfig, name)
		}
	}
	return nil
}

func (m *ToolArgsMatcher) matcherFor(argName string) ArgMatcher {
	if am, ok := m.PerArgMatchers[argName]; ok {
		return am
	}
	if m.DefaultMatcher != nil {
		return m.DefaultMatcher
	}
	return exactMatcher{}
}

// checkScore reports a matcher result whose score breaks the ArgMatcher
// contract.
func checkScore(am ArgMatcher, argName string, r MatchResult) error {
	if r.Score < 0 || r.Score > 1 || math.IsNaN(r.Score) {
		return fmt.Errorf("%w: matcher %q returned score %v for argument %q, want a value in [0, 1]", ErrInvalidConfig, am.Type(), r.Score, argName)
	}
	return nil
}

// Match compares actual, the arguments of a call of tool toolName, with
// expected.
//
// Match first calls [ToolArgsMatcher.Validate] and returns its error. Only the
// arguments named in expected are compared, in sorted name order. An expected
// argument missing from actual gets a mismatch with Score 0 and is never
// handed to a matcher. Arguments whose matcher is deterministic are compared
// first, one at a time; the others are then compared concurrently.
//
// When shortCircuit is true and a deterministic mismatch, a missing argument
// or a disallowed extra argument has already decided that the call does not
// match, the non-deterministic comparisons are skipped and left out of PerArg
// and Score. Use it when only Matched is needed.
//
// When a matcher returns an error, Match cancels the context of the
// comparisons still running, waits for them to return, and returns the first
// error. A matcher Score outside [0, 1] or NaN is reported as an error
// wrapping [ErrInvalidConfig].
//
// EXPERIMENTAL: ToolArgsMatcher.Match is experimental; its API and behavior may change or be removed in a later version.
func (m *ToolArgsMatcher) Match(ctx context.Context, toolName string, expected, actual map[string]any, shortCircuit bool) (ToolMatchResult, error) {
	if err := m.Validate(); err != nil {
		return ToolMatchResult{}, err
	}
	extraOK := true
	if m.DisallowExtraArgs {
		for name := range actual {
			if _, ok := expected[name]; !ok {
				extraOK = false
				break
			}
		}
	}
	names := make([]string, 0, len(expected))
	for name := range expected {
		names = append(names, name)
	}
	slices.Sort(names)

	results := make(map[string]MatchResult, len(expected))
	var deferred []string
	for _, name := range names {
		a, ok := actual[name]
		if !ok {
			results[name] = MatchResult{Reason: "The argument is missing from the call."}
			continue
		}
		am := m.matcherFor(name)
		if !am.IsDeterministic() {
			deferred = append(deferred, name)
			continue
		}
		r, err := am.Match(ctx, toolName, name, expected[name], a)
		if err != nil {
			return ToolMatchResult{}, err
		}
		if err := checkScore(am, name, r); err != nil {
			return ToolMatchResult{}, err
		}
		results[name] = r
	}

	decided := !extraOK
	for _, r := range results {
		decided = decided || !r.Matched
	}
	if len(deferred) > 0 && !(shortCircuit && decided) {
		deferredResults, err := m.matchConcurrently(ctx, toolName, deferred, expected, actual)
		if err != nil {
			return ToolMatchResult{}, err
		}
		for i, name := range deferred {
			results[name] = deferredResults[i]
		}
	}

	out := ToolMatchResult{Matched: extraOK, PerArg: results}
	var sum float64
	for _, r := range results {
		out.Matched = out.Matched && r.Matched
		sum += r.Score
	}
	switch {
	case len(results) > 0:
		out.Score = sum / float64(len(results))
	case len(expected) == 0:
		out.Score = 1
	}
	return out, nil
}

// matchConcurrently compares the named arguments concurrently. On the first
// error it cancels the comparisons still running, waits for all of them, and
// returns that error.
func (m *ToolArgsMatcher) matchConcurrently(ctx context.Context, toolName string, names []string, expected, actual map[string]any) ([]MatchResult, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	results := make([]MatchResult, len(names))
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
	)
	for i, name := range names {
		wg.Go(func() {
			am := m.matcherFor(name)
			r, err := am.Match(ctx, toolName, name, expected[name], actual[name])
			if err == nil {
				err = checkScore(am, name, r)
			}
			if err != nil {
				mu.Lock()
				if firstErr == nil {
					firstErr = err
					cancel()
				}
				mu.Unlock()
				return
			}
			results[i] = r
		})
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return results, nil
}
