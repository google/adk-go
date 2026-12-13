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

// Package a2ainternal holds process-local A2A relaying state.
package a2ainternal

import (
	"context"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/session"
)

// Failure records which parts of a relayed failure are ordinary output.
// The converter records provenance before artifact and status parts are merged.
// Unclassified parts, including those made by a custom event converter, are not
// forwarded by default. Using part identity allows local code to reorder or
// remove parts without changing the provenance of the remaining parts.
type Failure struct {
	ArtifactParts   map[*genai.Part]bool
	StructuredParts map[*genai.Part]bool
}

type trackingKey struct{}

type eventIdentity struct {
	invocationID string
	eventID      string
}

type registeredFailure struct {
	event      *session.Event
	provenance *Failure
}

type failureTracking struct {
	mu        sync.Mutex
	byPointer map[*session.Event]*Failure
	byID      map[eventIdentity]registeredFailure
}

// WithFailureTracking keeps failure provenance within one executor request,
// including when a runner shallow-copies a session event. The information is
// never placed in a serialized event or in peer-controlled custom metadata.
func WithFailureTracking(ctx context.Context) context.Context {
	return context.WithValue(ctx, trackingKey{}, &failureTracking{
		byPointer: make(map[*session.Event]*Failure),
		byID:      make(map[eventIdentity]registeredFailure),
	})
}

// IsTrackingFailure reports whether the caller is running an A2A executor.
func IsTrackingFailure(ctx context.Context) bool {
	tracking, _ := ctx.Value(trackingKey{}).(*failureTracking)
	return tracking != nil
}

// TrackFailure records failure provenance at a local A2A conversion boundary.
func TrackFailure(ctx context.Context, event *session.Event, failure *Failure) {
	tracking, _ := ctx.Value(trackingKey{}).(*failureTracking)
	if tracking == nil {
		return
	}
	tracking.mu.Lock()
	defer tracking.mu.Unlock()
	tracking.byPointer[event] = failure
	if event.ID == "" {
		return
	}
	key := eventIdentity{event.InvocationID, event.ID}
	if previous, ok := tracking.byID[key]; ok && previous.event != event {
		// A caller-provided ID can collide. A shallow copy of either event
		// can still be redacted, but its ordinary output is now ambiguous.
		tracking.byID[key] = registeredFailure{provenance: &Failure{}}
		return
	}
	tracking.byID[key] = registeredFailure{event: event, provenance: failure}
}

// FailureFor finds local provenance for an event or a shallow copy.
func FailureFor(ctx context.Context, event *session.Event) *Failure {
	tracking, _ := ctx.Value(trackingKey{}).(*failureTracking)
	if tracking == nil || event == nil {
		return nil
	}
	tracking.mu.Lock()
	defer tracking.mu.Unlock()
	if failure := tracking.byPointer[event]; failure != nil {
		return failure
	}
	if event.ID != "" {
		return tracking.byID[eventIdentity{event.InvocationID, event.ID}].provenance
	}
	return nil
}
