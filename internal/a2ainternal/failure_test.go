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

package a2ainternal

import (
	"fmt"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/session"
)

func TestFailureTrackingIdentity(t *testing.T) {
	ctx := WithFailureTracking(t.Context())
	other := WithFailureTracking(t.Context())
	a := &session.Event{ID: "event", InvocationID: "invocation"}
	b := &session.Event{ID: "event", InvocationID: "invocation"}
	part := &genai.Part{Text: "output"}
	first := &Failure{ArtifactParts: map[*genai.Part]bool{part: true}}
	second := &Failure{}
	TrackFailure(ctx, a, first)
	copied := *a
	if got := FailureFor(ctx, &copied); got != first {
		t.Fatal("a shallow copy should retain unambiguous provenance")
	}
	if got := FailureFor(other, a); got != nil {
		t.Fatal("separate execution must not inherit provenance")
	}
	TrackFailure(ctx, b, second)
	if FailureFor(ctx, a) != first || FailureFor(ctx, b) != second {
		t.Fatal("original pointers retain their own provenance across an ID collision")
	}
	if got := FailureFor(ctx, &copied); got == nil || len(got.ArtifactParts) != 0 || len(got.StructuredParts) != 0 {
		t.Fatal("an ambiguous event should retain no authorized parts")
	}
}

func TestFailureTrackingParallel(t *testing.T) {
	ctx := WithFailureTracking(t.Context())
	var group sync.WaitGroup
	for i := range 32 {
		group.Go(func() {
			// Reuse event IDs in different invocations, as can happen
			// with caller-provided UUID sources.
			event := &session.Event{ID: "event", InvocationID: fmt.Sprint(i)}
			failure := &Failure{}
			TrackFailure(ctx, event, failure)
			TrackFailure(ctx, event, failure)
			copied := *event
			if FailureFor(ctx, &copied) != failure {
				t.Error("parallel registration lost the event's provenance")
			}
		})
	}
	group.Wait()
}
