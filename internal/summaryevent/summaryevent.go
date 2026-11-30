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

// Package summaryevent builds the event that records a summary of session
// events: its range, authorship, filtered content, usage and identity.
//
// It is the one builder of that event. The framework's compactors use it and
// add the hole list they compute from the whole session; session/compaction
// exposes it to callers that run a summarizer themselves.
package summaryevent

import (
	"context"
	"fmt"
	"slices"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

// Build returns the event that carries summary as the summary of events: it
// derives the bounding box over them and applies the authorship a stored
// summary needs. Its Actions.Compaction.ExcludedEvents is empty, because
// naming the events inside the range that events leaves out needs the rest of
// the session.
//
// The returned event carries no ID, invocation ID or timestamp. Those are
// assigned when it is appended (see [Stamp]), and the invocation ID is
// deliberately fresh rather than one belonging to a covered turn, because
// sliding-window selection counts invocations.
//
// Only prose parts of summary survive into the stored event. Whatever a
// summarizer returns is replayed into later prompts as though the framework had
// produced it, so a function call it invented or was tricked into emitting
// cannot ride along, and a thought is not something the model chose to say.
//
// events must be non-empty, hold no nil element, and carry a uniform Branch
// and IsolationScope; summary must be non-nil and hold prose. usage may be
// nil. Bad input is an error rather than a silently broken event, because a
// compaction that stands for nothing still costs a model call and still leaves
// the prompt as large as it was.
func Build(events []*session.Event, summary *genai.Content, usage *genai.GenerateContentResponseUsageMetadata) (*session.Event, error) {
	if len(events) == 0 {
		return nil, fmt.Errorf("cannot summarize an empty event list")
	}
	// An empty summary is rejected, not just a nil one. Recording a compaction
	// whose content says nothing deletes the covered turns from every future
	// prompt and puts nothing in their place, which is worse than not
	// compacting at all.
	if !hasProse(summary) {
		return nil, fmt.Errorf("summary content is empty, so compacting would delete the covered events and replace them with nothing")
	}
	start, end, err := Bounds(events)
	if err != nil {
		return nil, err
	}

	// The summary inherits the branch and isolation scope of what it covers.
	// Every event in the window must belong to the same branch and isolation
	// scope so scoped or isolated content is never summarized into a record
	// visible outside its boundary.
	branch, scope := events[0].Branch, events[0].IsolationScope
	for i, ev := range events[1:] {
		if ev.Branch != branch || ev.IsolationScope != scope {
			return nil, fmt.Errorf("events[%d] has branch %q and isolation scope %q, want %q and %q",
				i+1, ev.Branch, ev.IsolationScope, branch, scope)
		}
	}

	// Only prose survives into the stored summary. Whatever the summarizer
	// returns is injected into later prompts verbatim, so a non-text part
	// reaches the model as if the framework had produced it. A hallucinated or
	// maliciously supplied FunctionCall would arrive unpaired, and a model may
	// act on it. A summary is prose by definition, so anything else is dropped.
	//
	// A surviving part is copied whole rather than rebuilt from its text, so
	// metadata that belongs with the prose travels with it.
	//
	// The thought signature is the exception, and it is dropped. A signature is
	// a handle on one model's own reasoning within one exchange, meant to be
	// handed back to that model on a later turn of the same exchange. This
	// content is not going back to the summarizer: it becomes the agent's prior
	// context, read by a different model on a different call, where the handle
	// means nothing.
	//
	// Carrying it is not free either. Re-recording the end-to-end test with and
	// without this line, the first request after a compaction went from 5,208
	// bytes on the wire to 1,883, and the whole cassette from 45,757 to 37,149,
	// on the path whose purpose is making prompts smaller. The signatures the
	// agent replays for its own earlier turns are untouched: those go back to
	// the model that issued them, which is what a signature is for.
	content := genai.Content{Role: "model"}
	for _, p := range summary.Parts {
		if !utils.IsProsePart(p) {
			continue
		}
		part := *p
		part.ThoughtSignature = nil
		content.Parts = append(content.Parts, &part)
	}
	if len(content.Parts) == 0 {
		return nil, fmt.Errorf("summary content holds no prose, so compacting would delete the covered events and replace them with nothing")
	}

	return &session.Event{
		// Authored as "user" because a summary is injected context rather than
		// something the agent said. It is re-authored as "model" when
		// materialized into a prompt, so the model reads it as prior context.
		Author:         "user",
		Branch:         branch,
		IsolationScope: scope,
		Actions: session.EventActions{
			Compaction: &session.EventCompaction{
				StartTimestamp:   start,
				EndTimestamp:     end,
				CompactedContent: &content,
			},
		},
		LLMResponse: model.LLMResponse{UsageMetadata: usage},
	}, nil
}

// Bounds returns the inclusive [start, end] timestamp bounding box of events.
// A compaction event carrying non-nil CompactedContent and non-zero
// StartTimestamp and EndTimestamp with EndTimestamp not before StartTimestamp
// contributes its [StartTimestamp, EndTimestamp] range rather than its own
// append Timestamp; every other event contributes its Timestamp. It returns an
// error when events is empty or holds a nil element.
func Bounds(events []*session.Event) (start, end time.Time, err error) {
	if len(events) == 0 {
		return time.Time{}, time.Time{}, fmt.Errorf("cannot summarize an empty event list")
	}
	// The window arrives from window selection rather than from a literal, and
	// the snapshot handed to a summarizer preserves nil elements, so a nil here
	// is an input to reject rather than a panic to hand back from the middle of
	// a turn whose tools have already run.
	for i, ev := range events {
		if ev == nil {
			return time.Time{}, time.Time{}, fmt.Errorf("events[%d] is nil", i)
		}
	}
	// The bounding box over the window is the true minimum and maximum
	// timestamp rather than its first and last element.
	//
	// A stored event list is in append order, and a timestamp is stamped when
	// an event is created, so two invocations in flight on one session leave
	// the list non-monotonic even with a single clock and no skew. Taking the
	// true minimum and maximum handles overlapping invocations cleanly, and the
	// covered set names any in-range exclusions separately.
	start, end = eventSpan(events[0])
	for _, ev := range events[1:] {
		lo, hi := eventSpan(ev)
		if lo.Before(start) {
			start = lo
		}
		if hi.After(end) {
			end = hi
		}
	}
	return start, end, nil
}

// eventSpan returns the [start, end] timestamp interval that ev represents.
//
// For a usable compaction event with valid, non-zero bounds, its covered range
// is used rather than its own append Timestamp: a stored compaction event is
// stamped when appended, which is after its EndTimestamp and often after a
// retained tail of raw events. Contentless, zero-bounded or inverted compaction
// records carry no usable coverage and fall back to ev.Timestamp.
func eventSpan(ev *session.Event) (start, end time.Time) {
	if rng := ev.Actions.Compaction; rng != nil &&
		rng.CompactedContent != nil &&
		!rng.StartTimestamp.IsZero() &&
		!rng.EndTimestamp.IsZero() &&
		!rng.EndTimestamp.Before(rng.StartTimestamp) {
		return rng.StartTimestamp, rng.EndTimestamp
	}
	return ev.Timestamp, ev.Timestamp
}

// Stamp fills in the identity fields [Build] leaves blank, so ev is ready to
// append, and returns ev. A field that is already set is kept. A nil ev
// returns nil.
//
// The invocation ID is deliberately fresh rather than borrowed from the covered
// turns: sliding-window selection counts invocations, and reusing a covered one
// would skew the next window. Both the ID and the timestamp come from
// [platform], so a test that installs providers keeps deterministic output.
func Stamp(ctx context.Context, ev *session.Event) *session.Event {
	if ev == nil {
		return nil
	}
	if ev.ID == "" {
		ev.ID = platform.NewUUID(ctx)
	}
	if ev.InvocationID == "" {
		ev.InvocationID = "e-" + platform.NewUUID(ctx)
	}
	if ev.Timestamp.IsZero() {
		ev.Timestamp = platform.Now(ctx)
	}
	return ev
}

// hasProse reports whether c carries at least one prose part.
func hasProse(c *genai.Content) bool {
	if c == nil {
		return false
	}
	return slices.ContainsFunc(c.Parts, utils.IsProsePart)
}
