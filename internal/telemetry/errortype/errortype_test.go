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

package errortype

import (
	"errors"
	"fmt"
	"testing"

	"google.golang.org/genai"
)

func TestAttribute(t *testing.T) {
	apiErr := genai.APIError{Code: 429}
	for _, tc := range []struct {
		name string
		err  error
		want string
	}{
		{"api error", apiErr, "429"},
		{"wrapped api error", fmt.Errorf("model call: %w", apiErr), "429"},
		{"other error", errors.New("boom"), "*errors.errorString"},
		{"explicit error type", With(errors.New("not found"), "SKILL_NOT_FOUND"), "SKILL_NOT_FOUND"},
		{"wrapped explicit error type", fmt.Errorf("outer: %w", With(errors.New("not found"), "RESOURCE_NOT_FOUND")), "RESOURCE_NOT_FOUND"},
		{"explicit error type wins over APIError", With(genai.APIError{Code: 404, Message: "missing"}, "SKILL_NOT_FOUND"), "SKILL_NOT_FOUND"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := Attribute(tc.err).Value.AsString(); got != tc.want {
				t.Errorf("Attribute() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestWith(t *testing.T) {
	sentinel := errors.New("not found")
	if got := With(nil, "SKILL_NOT_FOUND"); got != nil {
		t.Fatalf("With(nil, ...) = %v, want nil", got)
	}
	if got := With(sentinel, ""); got != sentinel {
		t.Fatalf("With(err, \"\") = %v, want original err", got)
	}
	wrapped := fmt.Errorf("outer: %w", With(fmt.Errorf("inner: %w", sentinel), "SKILL_NOT_FOUND"))
	if !errors.Is(wrapped, sentinel) {
		t.Fatalf("errors.Is(%v, sentinel) = false, want true", wrapped)
	}
	if got, want := wrapped.Error(), "outer: inner: not found"; got != want {
		t.Errorf("Error() = %q, want %q", got, want)
	}
}
