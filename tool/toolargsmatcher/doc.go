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

// Package toolargsmatcher compares the arguments of a tool call with an
// expected set of arguments, one argument at a time.
//
// A [ToolArgsMatcher] picks an [ArgMatcher] for each expected argument: the
// entry of PerArgMatchers for that argument name, or DefaultMatcher otherwise
// ([Exact] when unset). Only arguments named in the expected map are compared;
// an expected argument missing from the call never matches, and extra call
// arguments are allowed unless DisallowExtraArgs is set.
//
// The built-in matchers are [Exact], [Casefold], [NewNumeric], [Contains] and
// [Ignore]. Deterministic matchers run first, one at a time; non-deterministic
// matchers run concurrently afterwards, so a cheap mismatch can skip them when
// short-circuiting is enabled.
//
// EXPERIMENTAL: This package is experimental; its API and behavior may change or be removed in a later version.
package toolargsmatcher
