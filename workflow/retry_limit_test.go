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

package workflow

import (
	"errors"
	"fmt"
	"testing"

	"google.golang.org/adk/v2/agent"
)

// The default retry policy must not retry an exhausted model-call budget:
// the counter only grows within a run, so a retry would fail identically
// (wrapped the way a node surfaces it). A generic error stays retryable.
func TestDefaultRetryConfigExcludesLLMCallsLimit(t *testing.T) {
	rc := DefaultRetryConfig()
	if rc.ShouldRetry == nil {
		t.Fatal("DefaultRetryConfig().ShouldRetry is nil")
	}
	wrapped := fmt.Errorf("node %q: %w", "triage", agent.ErrLLMCallsLimitExceeded)
	if rc.ShouldRetry(wrapped) {
		t.Error("ShouldRetry(wrapped ErrLLMCallsLimitExceeded) = true, want false: a retry cannot un-exhaust the budget")
	}
	if !rc.ShouldRetry(errors.New("transient failure")) {
		t.Error("ShouldRetry(generic error) = false, want true (control case)")
	}
}
