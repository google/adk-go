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

package compactioninternal

import (
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/summaryevent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
)

// newSummaryEvent builds the event that carries a summary of events with
// [summaryevent.Build], and names the events of all inside its range that the
// summary does not stand for. Its input rules and errors are Build's.
func newSummaryEvent(events, all []*session.Event, summary *genai.Content, usage *genai.GenerateContentResponseUsageMetadata) (*session.Event, error) {
	ev, err := summaryevent.Build(events, summary, usage)
	if err != nil {
		return nil, err
	}
	c := ev.Actions.Compaction
	c.ExcludedEvents = holes(events, all, c.StartTimestamp, c.EndTimestamp)
	return ev, nil
}

// holes returns the in-range non-compaction events of all, inside [start,
// end], that events does not cover. events holds no nil element.
func holes(events, all []*session.Event, start, end time.Time) []session.EventRef {
	// The holes: events inside the range that this summary does not stand in
	// for, because window selection filtered them out. Everything else in the
	// range is covered, so the common case, a window with no holes in it,
	// records nothing here at all.
	//
	// Referred to by invocation and timestamp, which survive every backend,
	// rather than by event ID, which the Vertex AI service replaces on read.
	//
	// Being imprecise about a reference is not symmetric, and not safe in both
	// directions. A reference matching two events of one invocation that share
	// a timestamp leaves an extra event raw beside a summary of it, which is
	// visible and recoverable. A reference matching nothing does not fall back
	// to anything: coverage is the range minus the exclusions, so a hole that
	// fails to match stops being a hole, and the event it named is dropped in
	// favor of a summary that never described it. Over-naming is the direction
	// to prefer, and under-naming is the one that loses conversation.
	//
	// Window membership is therefore decided by identity rather than by the
	// same key. The window holds the very pointers the session holds, so this
	// is exact, where the key is not: an event outside the window colliding
	// with one inside it used to be read as summarized and recorded as no hole
	// at all, which is the under-naming case above. The synthetic seed is the
	// one window element absent from the session, and it matches nothing here,
	// which is correct because it stands for events rather than being one.
	summarized := make(map[*session.Event]struct{}, len(events))
	for _, ev := range events {
		summarized[ev] = struct{}{}
	}

	// A window rolling up an earlier summary carries it as its first element,
	// so everything that summary stood for is inside the new range while being
	// absent from the window. Those events are represented, transitively, and
	// recording them as holes is what makes a rolling summary fail to replace
	// the one it was built from: the new record then leaves out events the old
	// one covered, so it cannot subsume it, and every pass adds another summary
	// to the prompt instead of superseding the last. The exclusion list grows
	// with the session on top of that, since each pass inherits the previous
	// pass's holes.
	//
	// Only usable summaries cover earlier events, and only events sitting
	// before the rolled record (or before the earliest record in its
	// correction group) in the stream were covered by it. An event appended
	// after a rolled summary was never covered by it and must be recorded as a
	// hole if it falls inside the new range.
	var recAt []int
	var recs []*session.Event
	for j, ev := range all {
		if hasCompaction(ev) {
			recAt = append(recAt, j)
			recs = append(recs, ev)
		}
	}
	type rolledRange struct {
		pos int
		rng *session.EventCompaction
	}
	var rolled []rolledRange
	for _, ev := range events {
		if !HasUsableSummary(ev) {
			continue
		}
		matched := false
		for k, rec := range recs {
			if !HasUsableSummary(rec) {
				continue
			}
			if rec == ev || rec.Actions.Compaction == ev.Actions.Compaction || (ev.ID != "" && rec.ID == ev.ID) {
				pos, folded := foldCorrections(recAt[k], rec.Actions.Compaction, recAt, recs)
				rolled = append(rolled, rolledRange{pos: pos, rng: folded})
				matched = true
			}
		}
		if !matched {
			rolled = append(rolled, rolledRange{pos: len(all), rng: ev.Actions.Compaction})
		}
	}
	covered := func(i int, ev *session.Event) bool {
		for _, r := range rolled {
			if i < r.pos && inRange(ev, r.rng) && !excludes(r.rng, ev) {
				return true
			}
		}
		return false
	}

	var excluded []session.EventRef
	seen := make(map[string]struct{})
	for i, ev := range all {
		if ev == nil || hasCompaction(ev) {
			continue
		}
		if ev.Timestamp.Before(start) || ev.Timestamp.After(end) {
			continue
		}
		if _, ok := summarized[ev]; ok {
			continue
		}
		k := refKey(ev)
		if _, ok := seen[k]; ok {
			continue
		}
		if covered(i, ev) {
			continue
		}
		seen[k] = struct{}{}
		excluded = append(excluded, session.EventRef{InvocationID: ev.InvocationID, Timestamp: ev.Timestamp})
	}
	return excluded
}

// SanitizeSummary strips anything from a compaction record that must not reach
// a prompt, and reports whether the record is still usable.
//
// The framework builds a summary event and filters its content, but a plugin
// can replace that event wholesale on its way to the session, and the
// replacement went to storage unexamined. A plugin returning content with a
// text part and a FunctionCall got that unpaired call into a real model prompt,
// which is the exact thing the filter on the summarizer path exists to stop.
//
// Reports false when nothing usable survives, which the caller treats as a
// summary not worth storing rather than as an error: the plugin was within its
// rights to redact everything.
func SanitizeSummary(ev *session.Event) bool {
	if ev == nil || ev.Actions.Compaction == nil {
		return false
	}
	c := ev.Actions.Compaction.CompactedContent
	if c == nil {
		return false
	}
	kept := make([]*genai.Part, 0, len(c.Parts))
	for _, p := range c.Parts {
		if utils.IsProsePart(p) {
			kept = append(kept, new(*p))
		}
	}
	if len(kept) == 0 {
		return false
	}
	content := *c
	content.Parts = kept
	ev.Actions.Compaction.CompactedContent = &content
	return true
}

// refKey is the comparable form of an event's reference.
func refKey(ev *session.Event) string {
	if ev == nil {
		return ""
	}
	// Truncated to refResolution, like excludes, namesHole and coversAllOf.
	// Comparing at full nanoseconds here while they compare at microseconds is
	// one Truncate away from consistent, and the asymmetry bites on a backend
	// that restamps on read: a snapshot at full precision against a re-read
	// truncated to microseconds makes every pre-existing event look like a
	// racer, so every mid-turn summary is discarded.
	return ev.InvocationID + "@" + ev.Timestamp.UTC().Truncate(refResolution).Format(time.RFC3339Nano)
}
