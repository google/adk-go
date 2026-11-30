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
	"context"
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"google.golang.org/genai"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

func TestApply(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		events []*session.Event
		want   []string // event IDs in the order Apply returns them
	}{
		{
			name:   "no compaction events is a passthrough",
			events: []*session.Event{textEvent("a", "inv1", 1, "hi"), modelTextEvent("b", "inv1", 2, "hello")},
			want:   []string{"a", "b"},
		},
		{
			name: "covered events are replaced by the summary",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"),
				modelTextEvent("b", "inv1", 2, "a1"),
				textEvent("c", "inv2", 3, "q2"),
				modelTextEvent("d", "inv2", 4, "a2"),
				compactionEvent("s1", 5, 1, 4, "summary"),
				textEvent("e", "inv3", 6, "q3"),
			},
			want: []string{"s1", "e"},
		},
		{
			name: "events after the range survive",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"),
				modelTextEvent("b", "inv1", 2, "a1"),
				compactionEvent("s1", 3, 1, 2, "summary"),
				textEvent("c", "inv2", 4, "q2"),
				modelTextEvent("d", "inv2", 5, "a2"),
			},
			want: []string{"s1", "c", "d"},
		},
		{
			name: "an event predating the summary but outside its range survives",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "before the range"),
				textEvent("b", "inv2", 3, "q2"),
				modelTextEvent("c", "inv2", 4, "a2"),
				compactionEvent("s1", 5, 3, 4, "summary of inv2"),
			},
			want: []string{"a", "s1"},
		},
		{
			name: "a subsumed compaction is dropped along with its summary",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"),
				modelTextEvent("b", "inv1", 2, "a1"),
				compactionEvent("s1", 3, 1, 2, "narrow"),
				textEvent("c", "inv2", 4, "q2"),
				modelTextEvent("d", "inv2", 5, "a2"),
				compactionEvent("s2", 6, 1, 5, "wide"),
			},
			want: []string{"s2"},
		},
		{
			name: "partially overlapping compactions both survive",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"),
				textEvent("b", "inv2", 2, "q2"),
				compactionEvent("s1", 3, 1, 2, "left"),
				textEvent("c", "inv3", 4, "q3"),
				compactionEvent("s2", 5, 2, 4, "right"),
			},
			want: []string{"s1", "s2"},
		},
		{
			name: "an event tying the end timestamp counts as covered",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"),
				textEvent("b", "inv1", 2, "also at 2"),
				compactionEvent("s1", 3, 1, 2, "summary"),
			},
			want: []string{"s1"},
		},
		{
			name: "a compaction with no content is ignored entirely",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "q1"),
				{
					ID:        "s1",
					Timestamp: at(2),
					Actions:   session.EventActions{Compaction: &session.EventCompaction{StartTimestamp: at(1), EndTimestamp: at(1)}},
				},
			},
			want: []string{"a"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := ids(Apply(tc.events))
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestApplyMaterializesSummaryAsModelContent(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		compactionEvent("s1", 3, 1, 1, "the summary text"),
	}

	got := Apply(events)
	if len(got) != 1 {
		t.Fatalf("Apply() returned %d events, want 1: %v", len(got), ids(got))
	}
	summary := got[0]

	if summary.Author != "model" {
		t.Errorf("summary Author = %q, want %q", summary.Author, "model")
	}
	if !summary.Timestamp.Equal(at(1)) {
		t.Errorf("summary Timestamp = %v, want the compaction end timestamp %v", summary.Timestamp, at(1))
	}
	texts := utils.TextParts(utils.Content(summary))
	if diff := cmp.Diff([]string{"the summary text"}, texts); diff != "" {
		t.Errorf("summary text mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyDoesNotMutateInput(t *testing.T) {
	t.Parallel()

	stored := compactionEvent("s1", 3, 1, 2, "summary")
	events := []*session.Event{textEvent("a", "inv1", 1, "q1"), stored}

	Apply(events)

	// The stored event is what lives in the session; rewriting it in place
	// would corrupt history and make the next Apply see a bogus author.
	if stored.Author != "user" {
		t.Errorf("stored compaction Author = %q, want it left as %q", stored.Author, "user")
	}
	if !stored.Timestamp.Equal(at(3)) {
		t.Errorf("stored compaction Timestamp = %v, want it left at %v", stored.Timestamp, at(3))
	}
	if stored.LLMResponse.Content != nil {
		t.Errorf("stored compaction Content = %v, want it left nil", stored.LLMResponse.Content)
	}
}

func TestApplyRecoversCompactedLongRunningCall(t *testing.T) {
	t.Parallel()

	// A long-running call and its placeholder response are compacted away, and
	// the real result lands afterwards. Without recovery the surviving response
	// would be orphaned, which prompt assembly rejects.
	call := callEvent("call", "inv1", 2, "c1")
	call.LongRunningToolIDs = []string{"c1"}
	placeholder := responseEvent("placeholder", "inv1", 3, "c1")
	result := responseEvent("result", "inv2", 6, "c1")

	events := []*session.Event{
		textEvent("a", "inv1", 1, "please start the job"),
		call,
		placeholder,
		compactionEvent("s1", 5, 1, 3, "summary"),
		result,
	}

	got := Apply(events)
	if diff := cmp.Diff([]string{"s1", "call", "result"}, ids(got)); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyRecoversParallelSiblingResponse(t *testing.T) {
	t.Parallel()

	// Two parallel long-running calls in one event. Only one response survives
	// compaction; the sibling's final response must be re-injected so it does
	// not look like a still-pending call.
	call := multiCallEvent("call", "inv1", 2, "c1", "c2")
	call.LongRunningToolIDs = []string{"c1", "c2"}

	events := []*session.Event{
		textEvent("a", "inv1", 1, "start both"),
		call,
		responseEvent("ph1", "inv1", 3, "c1"),
		responseEvent("done2", "inv1", 4, "c2"),
		compactionEvent("s1", 6, 1, 4, "summary"),
		responseEvent("done1", "inv2", 7, "c1"),
	}

	got := Apply(events)
	if diff := cmp.Diff([]string{"s1", "call", "done2", "done1"}, ids(got)); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyLeavesNonLongRunningOrphanAlone(t *testing.T) {
	t.Parallel()

	// A response whose call was compacted but was never long-running signals a
	// genuine inconsistency. Recovery deliberately does not paper over it, so
	// downstream prompt assembly can surface the problem.
	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		callEvent("call", "inv1", 2, "c1"), // no LongRunningToolIDs
		compactionEvent("s1", 4, 1, 2, "summary"),
		responseEvent("result", "inv2", 5, "c1"),
	}

	got := Apply(events)
	if diff := cmp.Diff([]string{"s1", "result"}, ids(got)); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyIgnoresInvertedRange(t *testing.T) {
	t.Parallel()

	// session.EventCompaction is a plain struct, so a caller can build an
	// inverted range directly, bypassing NewSummaryEvent. Apply must not
	// materialize it, or the summary would duplicate raw events it never
	// covered.
	inverted := compactionEvent("s1", 5, 4, 1, "bogus summary")
	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		modelTextEvent("b", "inv1", 2, "a1"),
		inverted,
	}

	got := ids(Apply(events))
	if diff := cmp.Diff([]string{"a", "b"}, got); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

// TestContentlessCompactionIsNeverConversation guards the predicate split. An
// event declaring a compaction but carrying no content is bookkeeping, and must
// never be counted as a real turn by window selection.
func TestContentlessCompactionIsNeverConversation(t *testing.T) {
	t.Parallel()

	contentless := &session.Event{
		ID:           "s1",
		InvocationID: "e-compaction",
		Timestamp:    at(5),
		Actions: session.EventActions{
			Compaction: &session.EventCompaction{StartTimestamp: at(1), EndTimestamp: at(4)},
		},
	}

	if HasUsableSummary(contentless) {
		t.Error("HasUsableSummary() = true for a contentless compaction, want false (nothing to show a model)")
	}
	if !hasCompaction(contentless) {
		t.Error("hasCompaction() = false for a contentless compaction, want true (it is still bookkeeping)")
	}

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"), modelTextEvent("b", "inv1", 2, "a1"),
		textEvent("c", "inv2", 3, "q2"), modelTextEvent("d", "inv2", 4, "a2"),
		contentless,
	}

	// Its own invocation ID must not be counted toward the interval, and its
	// range must still act as the compaction boundary.
	if got := ids(selectSlidingWindow(events, 3, 0)); got != nil {
		t.Errorf("selectSlidingWindow() = %v, want nil: only 2 real invocations exist, so the interval of 3 is unmet", got)
	}
	if got := LatestCompactionEvent(events); got != contentless {
		t.Errorf("LatestCompactionEvent() = %v, want the contentless compaction (it still marks the boundary)", got)
	}

	// Assembly and selection have to agree about what a contentless record
	// covers. Assembly drops the record and keeps the four events raw, because
	// there is no summary to show instead. Selection used to read the same
	// record as covering them, so it offered them to no window: they were
	// permanently raw and permanently uncompactable at once, which is the
	// unbounded growth the whole model exists to remove.
	if got := ids(Apply(events)); !slices.Contains(got, "a") || !slices.Contains(got, "d") {
		t.Fatalf("Apply() = %v, want the raw events kept: a contentless record has no summary to stand in for them", got)
	}
	idx := newCoverIndex(events)
	for i, ev := range events {
		if hasCompaction(ev) {
			continue
		}
		if idx.coversAfter(i, ev) {
			t.Errorf("selection reports %q covered by a contentless record, but assembly keeps it raw, so it can never be summarized", ev.ID)
		}
	}
}

// TestApplyRecoveryBoundary pins exactly which orphans are recovered.
//
// The two cases differ only in whether the call was long-running, which is the
// whole basis of the gate. Recovery is deliberately not widened: an orphan with
// no long-running call is a genuine inconsistency, and guessing at it would hide
// a bug rather than surface one. Note that such an orphan is later dropped from
// the prompt silently by rearrangeEventsForFunctionResponsesInHistory.
func TestApplyRecoveryBoundary(t *testing.T) {
	t.Parallel()

	build := func(longRunning bool) []*session.Event {
		call := callEvent("call", "inv1", 2, "c1")
		if longRunning {
			call.LongRunningToolIDs = []string{"c1"}
		}
		return []*session.Event{
			textEvent("a", "inv1", 1, "start"),
			call,
			responseEvent("placeholder", "inv1", 3, "c1"),
			compactionEvent("s1", 5, 1, 3, "summary"),
			responseEvent("result", "inv2", 6, "c1"),
		}
	}

	tests := []struct {
		name        string
		longRunning bool
		want        []string
	}{
		{
			name:        "long-running call is restored so the response stays paired",
			longRunning: true,
			want:        []string{"s1", "call", "result"},
		},
		{
			name:        "non long-running call is not restored",
			longRunning: false,
			want:        []string{"s1", "result"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if diff := cmp.Diff(tc.want, ids(Apply(build(tc.longRunning)))); diff != "" {
				t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestApplyEqualRangeSummariesKeepCoverage checks that discarding one of two
// summaries with identical ranges does not also lose what they covered. The
// survivor spans the same events, so its content stands in for them.
//
// Equal ranges are not reachable from a single invocation, since each window
// starts after the previous compaction. They were a second-order consequence of
// two invocations compacting the same session concurrently, which the runner
// now prevents by re-reading and discarding a summary whose range was raced.
func TestApplyEqualRangeSummariesKeepCoverage(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "TURN-ONE"),
		modelTextEvent("b", "inv1", 2, "TURN-TWO"),
		compactionEvent("s1", 3, 1, 2, "SUM-1"),
		compactionEvent("s2", 4, 1, 2, "SUM-2"),
		textEvent("c", "inv2", 5, "TURN-FIVE"),
	}

	got := Apply(events)
	if diff := cmp.Diff([]string{"s2", "c"}, ids(got)); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
	// The covered span must still be represented by the surviving summary
	// rather than vanishing along with the discarded one.
	if texts := utils.TextParts(utils.Content(got[0])); len(texts) != 1 || texts[0] != "SUM-2" {
		t.Errorf("surviving summary content = %v, want SUM-2 standing in for the covered turns", texts)
	}
}

// TestApplyPreservesStreamOrder pins that Apply does not reorder by timestamp.
//
// Clock skew between writers, or the microsecond truncation the SQL backend
// applies, can leave a response with an earlier timestamp than the call it
// answers. Sorting on timestamp would then emit the response first.
func TestApplyPreservesStreamOrder(t *testing.T) {
	t.Parallel()

	call := callEvent("call", "inv1", 9, "c1")
	resp := responseEvent("resp", "inv1", 8, "c1") // earlier timestamp than its call
	events := []*session.Event{
		textEvent("u", "inv1", 1, "q"),
		compactionEvent("s1", 2, 1, 1, "SUM"),
		call,
		resp,
	}

	got := ids(Apply(events))
	if diff := cmp.Diff([]string{"s1", "call", "resp"}, got); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s\nthe response must not precede its call", diff)
	}
}

// TestApplySummaryPrecedesUncoveredTail pins where a summary lands when the
// event declaring it was appended some way after the range it covers.
//
// A compaction event follows the range it summarizes, but not necessarily
// immediately: raw turns can sit in between. Materializing the summary at the
// declaring event's own position would show the model a summary of older
// history after the newer turns it precedes.
func TestApplySummaryPrecedesUncoveredTail(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		modelTextEvent("b", "inv1", 2, "a1"),
		textEvent("c", "inv2", 3, "q2"),
		modelTextEvent("d", "inv2", 4, "a2"),
		// Covers only the first exchange, but is appended after the second.
		compactionEvent("s1", 5, 1, 2, "SUM"),
	}

	got := ids(Apply(events))
	if diff := cmp.Diff([]string{"s1", "c", "d"}, got); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s\nthe summary must precede the turns it does not cover", diff)
	}
}

// TestApplyContentlessRecordDoesNotEvictASummary checks that a compaction
// record carrying no content cannot subsume a real summary.
//
// Subsumption used to key on the weaker "declares a compaction" predicate while
// substitution kept only records with content, so a contentless record could
// evict a usable summary and leave nothing representing the range. A record like
// that reaches a session from a third-party Summarizer or a backend that
// round-trips the field lossily.
func TestApplyContentlessRecordDoesNotEvictASummary(t *testing.T) {
	t.Parallel()

	real := compactionEvent("s1", 3, 1, 2, "SUM")
	// A wider, contentless record recorded afterwards.
	blank := compactionEvent("s2", 4, 1, 2, "")
	blank.Actions.Compaction.CompactedContent = nil

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		modelTextEvent("b", "inv1", 2, "a1"),
		real,
		blank,
		textEvent("c", "inv2", 5, "q2"),
	}

	got := ids(Apply(events))
	if diff := cmp.Diff([]string{"s1", "c"}, got); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s\na contentless record must not destroy a summary already paid for", diff)
	}
}

// TestApplyToleratesNilEvents checks that Apply does not panic on a nil entry.
// Apply is reachable from an exported entry point, so a malformed list must be
// an input it survives rather than a crash.
func TestApplyToleratesNilEvents(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		nil,
		modelTextEvent("b", "inv1", 2, "a1"),
		compactionEvent("s1", 3, 1, 1, "SUM"),
		nil,
		textEvent("c", "inv2", 4, "q2"),
	}

	got := ids(Apply(events))
	if diff := cmp.Diff([]string{"s1", "b", "c"}, got); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

// TestApplyKeepsAnEventTheSummaryDidNotCover is the property the covered-ID set
// exists for.
//
// Choosing a window filters events out of the middle of its own span, by
// branch, by isolation scope and by what the retained tail holds back. A
// timestamp range covering the ends therefore covers those gaps too, and an
// event in a gap was dropped from every later prompt having been summarized by
// nothing. Its content was simply lost, with no summary standing in for it.
func TestApplyKeepsAnEventTheSummaryDidNotCover(t *testing.T) {
	t.Parallel()

	// The summary spans a..d but stands in only for a and d. Whatever kept b
	// and c out of the window, they were handed to no summarizer.
	summary := compactionEvent("s1", 9, 1, 4, "summary of a and d", excl("inv1", 2), excl("inv1", 3))
	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		textEvent("b", "inv1", 2, "sibling branch"),
		textEvent("c", "inv1", 3, "retained tail"),
		modelTextEvent("d", "inv1", 4, "a1"),
		summary,
	}

	got := ids(Apply(events))
	if diff := cmp.Diff([]string{"s1", "b", "c"}, got); diff != "" {
		t.Errorf("prompt events mismatch (-want +got):\n%s", diff)
	}
}

// TestApplyKeepsAnEventTiedToTheWindowHead pins the boundary case that a
// timestamp range cannot express.
//
// With events x@1, a@1 and b@3 and a window of [a b], the recorded range is
// [1..3] and x sits inside it while having been summarized by nothing. Ties are
// not hypothetical: the SQL backend truncates timestamps to microseconds, and
// the platform time provider makes replay deterministic.
func TestApplyKeepsAnEventTiedToTheWindowHead(t *testing.T) {
	t.Parallel()

	events := []*session.Event{
		textEvent("x", "inv1", 1, "tied to the head, never summarized"),
		textEvent("a", "inv1", 1, "q1"),
		modelTextEvent("b", "inv1", 3, "a1"),
		compactionEvent("s1", 9, 1, 3, "summary of a and b", excl("inv1", 1)),
	}

	// x keeps its place ahead of the summary, which is emitted where the first
	// event it does cover used to sit.
	//
	// "a" is kept too, and that is the cost of referring to an excluded event
	// by invocation and timestamp rather than by ID: the reference names both
	// events of the tied pair. Over-excluding leaves an event raw beside a
	// summary of it, which is visible and recoverable, and it buys a key that
	// survives a backend that reassigns event IDs. Under-excluding would delete
	// x, which is the failure this whole model exists to remove.
	got := ids(Apply(events))
	if diff := cmp.Diff([]string{"x", "a", "s1"}, got); diff != "" {
		t.Errorf("prompt events mismatch (-want +got):\n%s", diff)
	}
}

// selfWrappingSession returns itself from Unwrap, the shape a third-party
// session decorator can take by accident.
type selfWrappingSession struct{ staticSession }

func (s *selfWrappingSession) Unwrap() session.Session { return s }

// TestUnwrapSessionStopsOnACycle pins that unwrapping terminates.
//
// Unwrap is matched structurally, so any session with the method satisfies it,
// including one written outside this repository. A decorator that returns
// itself would spin the unwrap loop for ever and hang the invocation rather
// than fail it, so the loop gives up instead.
func TestUnwrapSessionStopsOnACycle(t *testing.T) {
	t.Parallel()

	s := &selfWrappingSession{}
	done := make(chan session.Session, 1)
	go func() { done <- UnwrapSession(s) }()

	select {
	case got := <-done:
		if got != session.Session(s) {
			t.Errorf("UnwrapSession returned %T, want the session it gave up on", got)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("UnwrapSession did not return: the unwrap loop has no cycle guard")
	}
}

// TestExcludesSurvivesABackendThatDropsPrecision pins that a hole still matches
// after a round trip through a store that keeps fewer digits than the clock.
//
// A reference is written from an event held in memory and compared against the
// same event read back. The SQL backend truncates event timestamps to
// microseconds while the compaction record travels beside them as JSON at full
// nanosecond precision, and the Vertex AI service takes the event timestamp
// from the server envelope while the reference comes from the client-written
// payload. Comparing exactly answered no for an event the reference names, and
// coverage is the range minus the exclusions, so answering no does not leave
// the event alone: it hands it to a summary that never saw it.
//
// On SQL this is currently masked, and only by accident. AppendEvent truncates
// the caller's event struct in place, so a reference built later from either
// copy agrees. That is an undocumented mutation of an argument the caller still
// owns, and tidying it away would silently start deleting conversation.
func TestExcludesSurvivesABackendThatDropsPrecision(t *testing.T) {
	t.Parallel()

	ns := time.Date(2026, 3, 4, 5, 6, 7, 123456789, time.UTC)
	rng := &session.EventCompaction{
		StartTimestamp: ns.Add(-time.Hour),
		EndTimestamp:   ns.Add(time.Hour),
		// Written at full precision, the way a record reaches storage.
		ExcludedEvents: []session.EventRef{{InvocationID: "inv1", Timestamp: ns}},
	}
	// Read back from a store that keeps microseconds.
	ev := &session.Event{ID: "a", InvocationID: "inv1", Timestamp: ns.Truncate(time.Microsecond)}

	if ev.Timestamp.Before(rng.StartTimestamp) || ev.Timestamp.After(rng.EndTimestamp) {
		t.Fatal("the event is outside the interval, so this test proves nothing")
	}
	if !excludes(rng, ev) {
		t.Error("the hole stopped matching after a round trip, so a summary that never saw this event now covers it")
	}
	// inRange is coverage: inside the interval and not named as a hole. The
	// hole matching is what keeps this event out of the summary's reach.
	if inRange(ev, rng) {
		t.Error("an event the record names as a hole is being treated as covered")
	}

	// The range test is deliberately not normalized. An event just past the end
	// was summarized by nothing, and widening the range to reach it is the
	// deletion this whole mechanism exists to prevent.
	past := &session.Event{ID: "b", InvocationID: "inv1", Timestamp: rng.EndTimestamp.Add(time.Nanosecond)}
	if inRange(past, rng) {
		t.Error("an event after the range end is being treated as covered")
	}
}

// mutableSession is a session whose event list can grow, the way every backend
// mutates its session object in place.
type mutableSession struct {
	staticSession
}

func (m *mutableSession) append(ev *session.Event) { m.events = append(m.events, ev) }

// TestRangeRacedSinceSeesAnAppendThroughALiveHandle pins that the race check
// can still detect a straggler when the caller only has one session object.
//
// RangeRaced compares two session handles. On the mid-turn path both arguments
// were the same live object, and every backend mutates that object in place, so
// the "before" state already contained whatever arrived during the model call
// and the comparison always found nothing. Capturing the identities up front is
// what makes the question answerable.
func TestRangeRacedSinceSeesAnAppendThroughALiveHandle(t *testing.T) {
	t.Parallel()

	sess := &mutableSession{staticSession{events: []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		modelTextEvent("b", "inv1", 2, "a1"),
	}}}
	summary := compactionEvent("s1", 9, 1, 3, "summary of the turn")

	before := KnownEventIDs(sess)

	// A sibling appends inside the range while the summarizer is working.
	sess.append(textEvent("straggler", "inv2", 3, "please do not lose me"))

	if RangeRaced(sess, sess, summary) {
		t.Error("RangeRaced() = true through one live handle, which it cannot actually detect")
	}
	if !RangeRacedSince(sess, before, summary) {
		t.Error("RangeRacedSince() = false, want true: an event landed inside the range during the call")
	}
}

// TestRangeRacedSinceSurvivesABackendThatRewritesEventIDs pins that the race
// guard identifies an event the way the rest of the package does.
//
// Keying on Event.ID looks natural and is the one field documented as not
// surviving storage: the Vertex AI service replaces it with a server resource
// name on read. The snapshot then holds client-side IDs and the re-read holds
// server ones, nothing matches, every event reads as a racer, and every summary
// is discarded after the model call that produced it was paid for. Tail
// retention, which is the only strategy that bounds prompt growth, could never
// store anything on that backend, and nothing would have said so.
func TestRangeRacedSinceSurvivesABackendThatRewritesEventIDs(t *testing.T) {
	t.Parallel()

	before := []*session.Event{
		textEvent("client-a", "inv1", 1, "q1"),
		modelTextEvent("client-b", "inv1", 2, "a1"),
	}
	known := KnownEventIDs(&staticSession{events: before})

	// The same two events read back from a store that assigned its own IDs.
	after := []*session.Event{
		textEvent("server-a", "inv1", 1, "q1"),
		modelTextEvent("server-b", "inv1", 2, "a1"),
	}
	summary := compactionEvent("s1", 9, 1, 2, "summary of the turn")

	if RangeRacedSince(&staticSession{events: after}, known, summary) {
		t.Error("RangeRacedSince() = true: the backend renamed the events and they were mistaken for racers")
	}

	// A genuine racer is still caught.
	withRacer := append(after, textEvent("server-c", "inv2", 2, "landed during the call"))
	if !RangeRacedSince(&staticSession{events: withRacer}, known, summary) {
		t.Error("RangeRacedSince() = false, want true: an event really did land inside the range")
	}
}

// TestRepairAfterAppendRescuesAStragglerFromThePrompt reproduces the loss the
// repair exists for, and proves the corrected record undoes it.
//
// The straggler is created before the range ends, stored after the last race
// check, and wins the race to append, so it sits before the summary in the
// stream and inside its range. The positional guard only refuses to cover
// events later in the stream, so it does not help, and no hole names the event
// because the hole list was computed before it existed.
func TestRepairAfterAppendRescuesAStragglerFromThePrompt(t *testing.T) {
	t.Parallel()

	before := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		modelTextEvent("b", "inv1", 2, "a1"),
	}
	known := KnownEventIDs(&staticSession{events: before})
	summary := compactionEvent("s1", 9, 1, 4, "summary of the turn")

	// A sibling's event, created at 3 (inside the range) and stored after the
	// check but before the summary.
	straggler := textEvent("straggler", "inv2", 3, "please do not lose me")
	stored := []*session.Event{before[0], before[1], straggler, summary}

	if got := ids(Apply(stored)); slices.Contains(got, "straggler") {
		t.Fatalf("prompt %v already keeps the straggler, so this test is not reproducing the loss", got)
	}

	repair := RepairAfterAppend(summary, known, &staticSession{events: stored})
	if repair == nil {
		t.Fatal("RepairAfterAppend() = nil, want a corrected record naming the straggler")
	}
	repair.ID = "s2"
	// Deliberately not setting a timestamp. The correction has to place itself
	// after the record it corrects, and hand-setting one here is what stopped
	// this test seeing that it did not.

	got := ids(Apply(append(stored, repair)))
	if !slices.Contains(got, "straggler") {
		t.Errorf("prompt %v still drops the straggler after the repair", got)
	}
	if slices.Contains(got, "s1") {
		t.Errorf("prompt %v keeps the record the correction replaces, so both summaries are shown", got)
	}
	if !slices.Contains(got, "s2") {
		t.Errorf("prompt %v lost the corrected summary", got)
	}

	// Nothing to repair when nothing landed.
	if r := RepairAfterAppend(summary, known, &staticSession{events: []*session.Event{before[0], before[1], summary}}); r != nil {
		t.Errorf("RepairAfterAppend() = %v, want nil when no straggler landed", r)
	}
}

// TestTwoCorrectionsKeepBothStragglers pins that records over one range are
// treated as corrections of each other rather than rivals.
//
// The repair pass writes the same content over the same range with a straggler
// added as a hole. Two stragglers land two corrections, and neither hole set
// contains the other, so choosing a winner drops the holes the loser named and
// that straggler is covered by a summary that never described it. The holes are
// unioned instead: a hole is the claim that an event was not summarized, and
// honoring one that was not needed leaves an event raw, which is visible,
// while ignoring one that was needed deletes conversation.
func TestTwoCorrectionsKeepBothStragglers(t *testing.T) {
	t.Parallel()

	stored := compactionEvent("s1", 9, 1, 6, "summary")
	x := textEvent("x", "invX", 3, "first straggler")
	y := textEvent("y", "invY", 4, "second straggler")
	a := compactionEvent("cA", 9, 1, 6, "summary", excl("invX", 3))
	b := compactionEvent("cB", 9, 1, 6, "summary", excl("invY", 4))

	got := ids(Apply([]*session.Event{x, y, stored, a, b}))
	for _, id := range []string{"x", "y"} {
		if !slices.Contains(got, id) {
			t.Errorf("prompt %v drops %q, which no summary describes", got, id)
		}
	}
	// Exactly one of the three records over that range materializes.
	n := 0
	for _, id := range []string{"s1", "cA", "cB"} {
		if slices.Contains(got, id) {
			n++
		}
	}
	if n != 1 {
		t.Errorf("prompt %v materializes %d records over one range, want 1", got, n)
	}
}

// TestRepairContextOutlivesTheCallersCancellation pins that the corrective
// write does not stop when the caller does.
//
// Storing a summary and correcting it is two appends, and in between the stored
// record claims a range wider than what it summarized. Running the correction
// on the caller's context meant a cancellation arriving in that gap -- a user
// hanging up mid-turn -- left the claim standing for good, so prompt assembly
// dropped those events from every later prompt with nothing standing in for
// them. That turned the rare loss the repair tolerates into a systematic one.
func TestRepairContextOutlivesTheCallersCancellation(t *testing.T) {
	t.Parallel()

	type ctxKey struct{}
	parent, cancel := context.WithCancel(context.WithValue(context.Background(), ctxKey{}, "carried"))
	repairCtx, cancelRepair := RepairContext(parent)
	defer cancelRepair()

	cancel()

	if err := repairCtx.Err(); err != nil {
		t.Errorf("repair context is %v once the caller canceled, want it still live: the summary is already stored and nothing has corrected its range", err)
	}
	if got, _ := repairCtx.Value(ctxKey{}).(string); got != "carried" {
		t.Errorf("repair context dropped the caller's values, got %q, want %q", got, "carried")
	}
	if _, ok := repairCtx.Deadline(); !ok {
		t.Error("repair context carries no deadline, so a wedged backend holds the goroutine open for ever")
	}
}

// TestARepairDoesNotCoverAnEventItNeverSaw pins that correcting a record does
// not widen what that record reaches on the stream axis.
//
// A correction shrinks coverage in the timestamp ordering, by naming a hole,
// and it is appended, so it moves forward in the stream ordering. Those are the
// feature's two orderings pulling in opposite directions: the positional guard
// used to be the surviving record's own position, so an event appended after
// the original but before its correction was out of reach of the record that
// summarized it and inside the reach of the record that replaced it. The repair
// pass then deleted an event by the very mechanism it was written to protect
// against, and nothing was left to notice, because selection agreed the event
// was covered and so never offered it to another window either.
//
// x is the straggler the repair names; y lands in the gap between the original
// and the correction. Neither was summarized, so both must stay raw.
func TestARepairDoesNotCoverAnEventItNeverSaw(t *testing.T) {
	t.Parallel()

	e1 := textEvent("e1", "inv1", 1, "q1")
	e2 := modelTextEvent("e2", "inv1", 2, "a1")
	x := textEvent("x", "inv2", 3, "straggler the repair names")
	stored := compactionEvent("s1", 9, 1, 4, "summary")
	// Created inside the range, stored after the repair re-read the session and
	// before the correction was appended, so no hole names it.
	y := textEvent("y", "inv2", 4, "landed in the gap")
	correction := compactionEvent("s2", 10, 1, 4, "summary", excl("inv2", 3))

	got := ids(Apply([]*session.Event{e1, e2, x, stored, y, correction}))

	for _, id := range []string{"x", "y"} {
		if !slices.Contains(got, id) {
			t.Errorf("prompt %v drops %q, which no summary describes", got, id)
		}
	}
	if !slices.Contains(got, "s2") {
		t.Errorf("prompt %v lost the corrected summary", got)
	}
	if slices.Contains(got, "s1") {
		t.Errorf("prompt %v shows both the record and its correction", got)
	}
}

// TestNoEventIsDroppedWithoutHavingBeenSummarized is a property test over
// randomly shaped sessions, asserting the one invariant the design rests on.
//
// Coverage is decided in two places with two different notions of order. Window
// selection asks whether a later record already covers an event, by stream
// position. Prompt assembly asks whether a surviving record covers it, by
// timestamp range and holes. Every defect found in this area has been those two
// disagreeing: subsumption deciding on timestamps while coverage decides on
// position, a trim walking past a tie without re-checking balance, a correction
// losing a hole to an ordering tie.
//
// The invariant has to name what a summarizer actually saw, not what a range
// happens to span. Asserting only that a dropped event falls inside some
// surviving range is very nearly the definition of being dropped, and a first
// version of this test did exactly that and passed against code with the
// defects reintroduced. Each generated record therefore carries the window it
// was built from, and the assertion is that a dropped event was in the window
// of a record that survived.
//
// What this does and does not buy, stated plainly so it is not mistaken for
// more than it is. It explores three thousand random sessions and it can fail:
// it found the unsoundness in unionHolesOverIdenticalRanges during development,
// where records sharing an interval but carrying different summaries were being
// merged as though they were corrections of one another. It does not currently
// generate the shapes that reproduce the tie-safe cut, the hole union, or the
// content check, so it is breadth rather than a substitute for the targeted
// tests that pin those, which are TestWindowNeverEndsBetweenACallAndItsResponse,
// TestTwoCorrectionsKeepBothStragglers and TestTwoRecordsOverOneRange.
func TestNoEventIsDroppedWithoutHavingBeenSummarized(t *testing.T) {
	t.Parallel()

	rnd := rand.New(rand.NewPCG(1, 2))
	for trial := range 3000 {
		events, summarized := randomSession(rnd)
		out := Apply(events)

		kept := make(map[string]bool, len(out))
		survived := make(map[string]bool)
		for _, ev := range out {
			kept[ev.ID] = true
			if hasCompaction(ev) {
				survived[ev.ID] = true
			}
		}

		for _, ev := range events {
			if hasCompaction(ev) || kept[ev.ID] {
				continue
			}
			described := false
			for recID, window := range summarized {
				if survived[recID] && window[ev.ID] {
					described = true
					break
				}
			}
			if !described {
				t.Fatalf("trial %d: event %q was dropped from the prompt and no surviving summary was built from it\nsession: %v\nprompt:  %v",
					trial, ev.ID, ids(events), ids(out))
			}
		}
	}
}

// randomSession builds a session with the shapes that have produced defects:
// tied timestamps, tool pairs, records over identical ranges, and records whose
// window skips events inside their own span.
//
// Records are built the way the compactor builds them, from an explicit window,
// with a hole for every event inside the range that the window left out. A
// session generated this way loses nothing unless the code under test is wrong.
// It returns the events and, per record ID, the set of events that record was
// built from.
func randomSession(rnd *rand.Rand) ([]*session.Event, map[string]map[string]bool) {
	var events []*session.Event
	summarized := make(map[string]map[string]bool)
	ts := 1
	// Records may share an instant with each other, which is the shape that
	// produces independent summaries over one range. A raw event may not land
	// inside a range that already exists: that is the append-window case, where
	// the holes were computed before the event existed, and RepairAfterAppend
	// handles it on the write side. Generating it here would assert that prompt
	// assembly should tolerate a state the pipeline repairs.
	var maxRecordEnd time.Time
	rawAt := func() int {
		for !maxRecordEnd.IsZero() && !at(ts).After(maxRecordEnd) {
			ts++
		}
		return ts
	}
	n := 5 + rnd.IntN(14)
	for i := range n {
		switch rnd.IntN(6) {
		case 0: // a tool pair, sometimes sharing a timestamp
			id := fmt.Sprintf("c%d", i)
			events = append(events, callEvent(fmt.Sprintf("call%d", i), fmt.Sprintf("inv%d", i), rawAt(), id))
			if rnd.IntN(2) == 0 {
				ts++
			}
			events = append(events, responseEvent(fmt.Sprintf("resp%d", i), fmt.Sprintf("inv%d", i), rawAt(), id))
		case 1, 2: // compact a window of what exists so far
			var raw []*session.Event
			for _, ev := range events {
				if !hasCompaction(ev) {
					raw = append(raw, ev)
				}
			}
			if len(raw) < 2 {
				break
			}
			lo := rnd.IntN(len(raw) - 1)
			hi := lo + 1 + rnd.IntN(len(raw)-lo-1)
			window := make(map[string]bool)
			var chosen []*session.Event
			for j := lo; j <= hi; j++ {
				// Sometimes skip one inside the span, which is what branch and
				// tail filtering do, and what holes exist to record.
				if j != lo && j != hi && rnd.IntN(4) == 0 {
					continue
				}
				window[raw[j].ID] = true
				chosen = append(chosen, raw[j])
			}
			start, end := chosen[0].Timestamp, chosen[len(chosen)-1].Timestamp
			var holes []session.EventRef
			for _, ev := range raw {
				if window[ev.ID] {
					continue
				}
				if !ev.Timestamp.Before(start) && !ev.Timestamp.After(end) {
					holes = append(holes, session.EventRef{InvocationID: ev.InvocationID, Timestamp: ev.Timestamp})
				}
			}
			recID := fmt.Sprintf("s%d", i)
			rec := &session.Event{
				ID: recID, InvocationID: "sum" + recID, Timestamp: at(ts), Author: "user",
				Actions: session.EventActions{Compaction: &session.EventCompaction{
					StartTimestamp: start, EndTimestamp: end,
					CompactedContent: genai.NewContentFromText("summary "+recID, "model"),
					ExcludedEvents:   holes,
				}},
			}
			events = append(events, rec)
			summarized[recID] = window
			if maxRecordEnd.IsZero() || end.After(maxRecordEnd) {
				maxRecordEnd = end
			}
		case 3: // a correction: the same range again, naming one more hole
			var recs []*session.Event
			for _, ev := range events {
				if hasCompaction(ev) {
					recs = append(recs, ev)
				}
			}
			if len(recs) == 0 {
				break
			}
			src := recs[rnd.IntN(len(recs))]
			var straggler *session.Event
			for _, ev := range events {
				if hasCompaction(ev) || summarized[src.ID][ev.ID] {
					continue
				}
				if inRange(ev, src.Actions.Compaction) {
					straggler = ev
					break
				}
			}
			if straggler == nil {
				break
			}
			recID := fmt.Sprintf("fix%d", i)
			fixed := *src.Actions.Compaction
			fixed.ExcludedEvents = append(slices.Clone(src.Actions.Compaction.ExcludedEvents),
				session.EventRef{InvocationID: straggler.InvocationID, Timestamp: straggler.Timestamp})
			events = append(events, &session.Event{
				ID: recID, InvocationID: "sum" + recID, Timestamp: src.Timestamp, Author: "user",
				Actions: session.EventActions{Compaction: &fixed},
			})
			summarized[recID] = summarized[src.ID]
		default:
			events = append(events, textEvent(fmt.Sprintf("e%d", i), fmt.Sprintf("inv%d", i), rawAt(), "text"))
		}
		if rnd.IntN(3) != 0 {
			ts++
		}
	}
	return events, summarized
}

// TestARescuedStragglerCanStillBeSummarized pins that window selection and
// prompt assembly agree about a record that assembly discards.
//
// After a repair the store holds the flawed record and its correction.
// Assembly subsumes the flawed one and leaves the straggler raw, which is
// right. Selection indexed every record, found the flawed one first, saw no
// hole for the straggler and called it covered, so the event was never offered
// to another window. It could not be lost and could not be summarized either,
// which is outside the bound tail retention exists to enforce, and it
// accumulates one event per lost append race.
func TestARescuedStragglerCanStillBeSummarized(t *testing.T) {
	t.Parallel()

	before := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		modelTextEvent("b", "inv1", 2, "a1"),
	}
	known := KnownEventIDs(&staticSession{events: before})
	stored := compactionEvent("s1", 9, 1, 4, "summary")
	straggler := textEvent("straggler", "inv2", 3, "please summarize me eventually")

	all := []*session.Event{before[0], before[1], straggler, stored}
	repair := RepairAfterAppend(stored, known, &staticSession{events: all})
	if repair == nil {
		t.Fatal("RepairAfterAppend() = nil, want a correction naming the straggler")
	}
	repair.ID = "s2"
	all = append(all, repair)

	// Assembly keeps it raw, which is the round-6 behavior.
	if !slices.Contains(ids(Apply(all)), "straggler") {
		t.Fatal("the straggler is not in the prompt, so this test is not reproducing the case")
	}

	// Selection must therefore still offer it: the record that hides it is one
	// assembly discards.
	if newCoverIndex(all).coversAfter(2, straggler) {
		t.Error("selection reads the straggler as covered, so no future window can ever summarize it")
	}
}

// TestSelectionSkipsASubsumedRecordItsHolesDoNotCover pins the subsumption
// guard in newCoverIndex, which the hole union hides in the common case.
//
// Two records over one interval are corrections of each other only when they
// carry the same summary text; with different text they are independent
// summaries of the same span, and foldCorrections deliberately refuses to merge
// their holes. Subsumption over an identical range is decided by position alone
// and deliberately without comparing holes, so the later record evicts the
// earlier one even though the earlier one claims to cover more.
//
// That combination is what the guard is for. Assembly keeps only the survivor,
// whose hole leaves x raw; selection, if it indexes the evicted record too,
// reads x as covered because that record names no hole for it. x is then
// permanently raw and permanently uncompactable at once -- the same divergence
// as a contentless record, reached by a different route.
//
// Removing the hole union alone does not expose this, which is why the guard
// needs a case of its own.
func TestSelectionSkipsASubsumedRecordItsHolesDoNotCover(t *testing.T) {
	t.Parallel()

	e1 := textEvent("e1", "inv1", 1, "q1")
	x := textEvent("x", "inv2", 2, "the event only one record excludes")
	e3 := textEvent("e3", "inv3", 3, "q3")
	// Same range, different summaries, so they are not corrections of each
	// other and their holes are not merged. The later one names x; the earlier
	// one, which it evicts, does not.
	earlier := compactionEvent("s1", 9, 1, 3, "summary A")
	later := compactionEvent("s2", 10, 1, 3, "summary B", excl("inv2", 2))

	events := []*session.Event{e1, x, e3, earlier, later}

	if got := ids(Apply(events)); !slices.Contains(got, "x") {
		t.Fatalf("prompt %v drops x, which the surviving record excludes", got)
	}

	idx := newCoverIndex(events)
	for i, ev := range events {
		if hasCompaction(ev) || ev.ID != "x" {
			continue
		}
		if idx.coversAfter(i, ev) {
			t.Error("selection reports x covered by the record that was subsumed, while assembly keeps it raw: x can never be summarized")
		}
	}
}

func TestRecoverCompactedFunctionCallsSkipsEmptyIDs(t *testing.T) {
	t.Parallel()

	t.Run("nil slice", func(t *testing.T) {
		t.Parallel()
		if got := Apply(nil); got != nil {
			t.Errorf("Apply(nil) = %v, want nil", got)
		}
	})

	mixedCall := newEvent("call", "inv1", 3, "model",
		&genai.Part{FunctionCall: &genai.FunctionCall{ID: "lr-1", Name: "job"}},
		&genai.Part{FunctionCall: &genai.FunctionCall{ID: "", Name: "legacy"}},
	)
	mixedCall.LongRunningToolIDs = []string{"lr-1"}

	emptyBeforeNamedSiblings := newEvent("call", "inv1", 3, "model",
		&genai.Part{FunctionCall: &genai.FunctionCall{ID: "", Name: "legacy"}},
		&genai.Part{FunctionCall: &genai.FunctionCall{ID: "lr-1", Name: "job"}},
		&genai.Part{FunctionCall: &genai.FunctionCall{ID: "sib-1", Name: "tool_sib-1"}},
	)
	emptyBeforeNamedSiblings.LongRunningToolIDs = []string{"lr-1", "sib-1"}

	idlessCall := newEvent("idlessCall", "inv1", 2, "model",
		&genai.Part{FunctionCall: &genai.FunctionCall{ID: "", Name: "legacy"}},
	)
	idlessCall.LongRunningToolIDs = []string{""}

	nilElemCall := callEvent("call", "inv1", 2, "lr-1")
	nilElemCall.LongRunningToolIDs = []string{"lr-1"}

	tests := []struct {
		name   string
		events []*session.Event
		want   []string
	}{
		{
			name: "recovered call with empty-ID sibling ignores compacted empty-ID response",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start job"),
				newEvent("idlessResp", "inv1", 2, "user",
					&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "", Name: "legacy", Response: map[string]any{"result": "unrelated"}}},
				),
				mixedCall,
				responseEvent("ph1", "inv1", 4, "lr-1"),
				compactionEvent("s1", 5, 1, 4, "summary"),
				responseEvent("done1", "inv2", 6, "lr-1"),
			},
			want: []string{"s1", "call", "done1"},
		},
		{
			name: "empty-ID call before named siblings skips empty-ID response and recovers named sibling",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start jobs"),
				newEvent("idlessResp", "inv1", 2, "user",
					&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "", Name: "legacy", Response: map[string]any{"result": "unrelated"}}},
				),
				emptyBeforeNamedSiblings,
				responseEvent("ph1", "inv1", 4, "lr-1"),
				responseEvent("doneSib1", "inv1", 5, "sib-1"),
				compactionEvent("s1", 6, 1, 5, "summary"),
				responseEvent("done1", "inv2", 7, "lr-1"),
			},
			want: []string{"s1", "call", "doneSib1", "done1"},
		},
		{
			name: "surviving empty-ID response does not recover empty-ID long-running call",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				idlessCall,
				compactionEvent("s1", 3, 1, 2, "summary"),
				newEvent("survivingEmptyResp", "inv2", 4, "user",
					&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "", Name: "legacy", Response: map[string]any{"result": "done"}}},
				),
			},
			want: []string{"s1", "survivingEmptyResp"},
		},
		{
			name: "nil slice and nil elements during recovery",
			events: []*session.Event{
				nil,
				textEvent("a", "inv1", 1, "start"),
				nilElemCall,
				nil,
				responseEvent("ph1", "inv1", 3, "lr-1"),
				compactionEvent("s1", 5, 1, 3, "summary"),
				nil,
				responseEvent("done1", "inv2", 6, "lr-1"),
			},
			want: []string{"s1", "call", "done1"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := ids(Apply(tc.events))
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestRecoverCompactedFunctionCallsDeduplicatesSharedSiblingResponse(t *testing.T) {
	t.Parallel()

	call := multiCallEvent("call", "inv1", 2, "c1", "c2", "c3")
	call.LongRunningToolIDs = []string{"c1", "c2", "c3"}

	ph := newEvent("ph", "inv1", 3, "user",
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "tool_c1", Response: map[string]any{"status": "pending"}}},
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c2", Name: "tool_c2", Response: map[string]any{"status": "pending"}}},
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c3", Name: "tool_c3", Response: map[string]any{"status": "pending"}}},
	)
	sharedDone23 := newEvent("sharedDone23", "inv1", 4, "user",
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c2", Name: "tool_c2", Response: map[string]any{"result": "done2"}}},
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c3", Name: "tool_c3", Response: map[string]any{"result": "done3"}}},
	)
	sharedTieA := newEvent("sharedTieA", "inv1", 4, "user",
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c2", Name: "tool_c2", Response: map[string]any{"result": "tieA2"}}},
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c3", Name: "tool_c3", Response: map[string]any{"result": "tieA3"}}},
	)
	sharedTieB := newEvent("sharedTieB", "inv1", 4, "user",
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c2", Name: "tool_c2", Response: map[string]any{"result": "tieB2"}}},
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c3", Name: "tool_c3", Response: map[string]any{"result": "tieB3"}}},
	)

	tests := []struct {
		name   string
		events []*session.Event
		want   []string
	}{
		{
			name: "shared final sibling response injected once over placeholder",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start all three"),
				call,
				ph,
				sharedDone23,
				compactionEvent("s1", 6, 1, 4, "summary"),
				responseEvent("done1", "inv2", 7, "c1"),
			},
			want: []string{"s1", "call", "sharedDone23", "done1"},
		},
		{
			name: "equal-timestamp sibling responses keep later source order",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start all three"),
				call,
				ph,
				sharedTieA,
				sharedTieB,
				compactionEvent("s1", 6, 1, 4, "summary"),
				responseEvent("done1", "inv2", 7, "c1"),
			},
			want: []string{"s1", "call", "sharedTieB", "done1"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := ids(Apply(tc.events))
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestRecoverCompactedFunctionCallsReinjectsSharedCallEventOnce(t *testing.T) {
	t.Parallel()

	call := multiCallEvent("call", "inv1", 2, "c1", "c2")
	call.LongRunningToolIDs = []string{"c1", "c2"}
	stored := compactionEvent("s1", 5, 1, 4, "summary")

	events := []*session.Event{
		textEvent("a", "inv1", 1, "start both"),
		call,
		responseEvent("ph1", "inv1", 3, "c1"),
		responseEvent("ph2", "inv1", 4, "c2"),
		stored,
		responseEvent("done1", "inv2", 6, "c1"),
		responseEvent("done2", "inv3", 7, "c2"),
	}

	const workers = 8
	start := make(chan struct{})
	results := make(chan []string, workers)
	for range workers {
		go func() {
			<-start
			results <- ids(Apply(events))
		}()
	}
	close(start)

	want := []string{"s1", "call", "done1", "done2"}
	for i := range workers {
		got := <-results
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("worker %d Apply() mismatch (-want +got):\n%s", i, diff)
		}
	}
	if stored.Author != "user" {
		t.Errorf("stored.Author = %q, want %q", stored.Author, "user")
	}
	if stored.LLMResponse.Content != nil {
		t.Errorf("stored.LLMResponse.Content = %v, want nil", stored.LLMResponse.Content)
	}
}

func TestApplyCombinedCallAndResponseDoesNotBindToItself(t *testing.T) {
	t.Parallel()

	// An event's responses answer calls from earlier events, so a call in the
	// same event never owns them.
	compactedCombined := newEvent("combined", "inv1", 2, "model",
		&genai.Part{FunctionCall: &genai.FunctionCall{ID: "lr", Name: "tool_lr"}},
		&genai.Part{FunctionCall: &genai.FunctionCall{ID: "x", Name: "tool_x"}},
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "x", Name: "tool_x", Response: map[string]any{"result": "ok"}}},
	)
	compactedCombined.LongRunningToolIDs = []string{"lr"}

	earlierCall := callEvent("earlierCall", "inv1", 2, "x")
	earlierCall.LongRunningToolIDs = []string{"x"}
	survivingCombined := callAndResponseEvent("combined", "inv2", 6, "x")
	survivingCombined.LongRunningToolIDs = []string{"x"}

	tests := []struct {
		name   string
		events []*session.Event
		want   []string
	}{
		{
			name: "compacted_combined_event_is_not_reinjected_as_its_own_sibling",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				compactedCombined,
				responseEvent("phLR", "inv1", 3, "lr"),
				compactionEvent("s1", 5, 1, 3, "summary"),
				responseEvent("doneLR", "inv2", 6, "lr"),
			},
			want: []string{"s1", "combined", "doneLR"},
		},
		{
			name: "surviving_combined_event_recovers_earlier_compacted_call_with_same_id",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				earlierCall,
				responseEvent("ph", "inv1", 3, "x"),
				compactionEvent("s1", 5, 1, 3, "summary"),
				survivingCombined,
			},
			want: []string{"s1", "earlierCall", "combined"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if diff := cmp.Diff(tc.want, ids(Apply(tc.events))); diff != "" {
				t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestApplyLaterNonLongRunningCallShadowsCompactedLongRunningCall(t *testing.T) {
	t.Parallel()

	// The surviving response answers the later ordinary call, not the older
	// long-running call that reused its ID, so nothing is recovered.
	oldLR := callEvent("oldLR", "inv1", 2, "shared")
	oldLR.LongRunningToolIDs = []string{"shared"}

	events := []*session.Event{
		textEvent("a", "inv1", 1, "start"),
		oldLR,
		responseEvent("oldDone", "inv1", 3, "shared"),
		callEvent("laterSync", "inv2", 4, "shared"),
		compactionEvent("s1", 5, 1, 4, "summary"),
		responseEvent("orphanResp", "inv2", 6, "shared"),
	}

	if diff := cmp.Diff([]string{"s1", "orphanResp"}, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyRecoversMultipleCompactedOccurrencesOfSameID(t *testing.T) {
	t.Parallel()

	// Two long-running calls reuse one ID across two compactions. Each
	// surviving response recovers the call it answers.
	call1 := callEvent("call1", "inv1", 1, "shared")
	call1.LongRunningToolIDs = []string{"shared"}
	call2 := callEvent("call2", "inv3", 5, "shared")
	call2.LongRunningToolIDs = []string{"shared"}

	events := []*session.Event{
		call1,
		responseEvent("ph1", "inv1", 2, "shared"),
		compactionEvent("s1", 3, 1, 2, "sum1"),
		responseEvent("done1", "inv2", 4, "shared"),
		call2,
		responseEvent("ph2", "inv3", 6, "shared"),
		compactionEvent("s2", 7, 5, 6, "sum2"),
		responseEvent("done2", "inv4", 8, "shared"),
	}

	got := Apply(events)
	if diff := cmp.Diff([]string{"s1", "call1", "done1", "s2", "call2", "done2"}, ids(got)); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"call1", "ph1", "s1", "done1", "call2", "ph2", "s2", "done2"}, ids(events)); diff != "" {
		t.Errorf("Apply() modified its input (-want +got):\n%s", diff)
	}
}

func TestApplyMultiPartResponseRecoversDistinctCallsInPartOrder(t *testing.T) {
	t.Parallel()

	// One surviving event answers two compacted calls. Both come back before
	// it, in the order of its response parts.
	call1 := callEvent("call1", "inv1", 2, "c1")
	call1.LongRunningToolIDs = []string{"c1"}
	call2 := callEvent("call2", "inv2", 4, "c2")
	call2.LongRunningToolIDs = []string{"c2"}
	bothDone := newEvent("bothDone", "inv3", 7, "user",
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c2", Name: "tool_c2", Response: map[string]any{"result": "ok"}}},
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "tool_c1", Response: map[string]any{"result": "ok"}}},
	)

	events := []*session.Event{
		textEvent("a", "inv1", 1, "start"),
		call1,
		responseEvent("ph1", "inv1", 3, "c1"),
		call2,
		responseEvent("ph2", "inv2", 5, "c2"),
		compactionEvent("s1", 6, 1, 5, "summary"),
		bothDone,
	}

	if diff := cmp.Diff([]string{"s1", "call2", "call1", "bothDone"}, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyLeavesSurvivingLongRunningCallUnchanged(t *testing.T) {
	t.Parallel()

	// The long-running call is still in the prompt, so it must not be added a
	// second time.
	call := callEvent("call", "inv2", 4, "lr1")
	call.LongRunningToolIDs = []string{"lr1"}

	events := []*session.Event{
		textEvent("a", "inv1", 1, "q1"),
		modelTextEvent("b", "inv1", 2, "a1"),
		compactionEvent("s1", 3, 1, 2, "summary"),
		call,
		responseEvent("done", "inv2", 5, "lr1"),
	}

	if diff := cmp.Diff([]string{"s1", "call", "done"}, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyRecoversCompactedSiblingsInCallPartOrder(t *testing.T) {
	t.Parallel()

	// The sibling responses arrived in reverse order; they come back in the
	// order of the recovered event's call parts.
	call := multiCallEvent("call", "inv1", 1, "lr1", "sibA", "sibB")
	call.LongRunningToolIDs = []string{"lr1"}

	events := []*session.Event{
		call,
		responseEvent("phLR", "inv1", 2, "lr1"),
		responseEvent("doneSibB", "inv1", 3, "sibB"),
		responseEvent("doneSibA", "inv1", 4, "sibA"),
		compactionEvent("s1", 5, 1, 4, "summary"),
		responseEvent("doneLR", "inv2", 6, "lr1"),
	}

	if diff := cmp.Diff([]string{"s1", "call", "doneSibA", "doneSibB", "doneLR"}, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplySiblingRecoveryKeepsHigherTimestampOverLaterArrival(t *testing.T) {
	t.Parallel()

	// A sibling response stored later but stamped earlier, as with clock skew
	// between writers, does not replace the newer one.
	call := multiCallEvent("call", "inv1", 1, "lr1", "c2")
	call.LongRunningToolIDs = []string{"lr1", "c2"}

	events := []*session.Event{
		call,
		responseEvent("ph1", "inv1", 2, "lr1"),
		responseEvent("newer", "inv1", 4, "c2"),
		responseEvent("older", "inv1", 3, "c2"),
		compactionEvent("s1", 5, 1, 4, "summary"),
		responseEvent("done1", "inv2", 6, "lr1"),
	}

	if diff := cmp.Diff([]string{"s1", "call", "newer", "done1"}, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyDeduplicatesSharedSiblingResponseAcrossRecoveredCalls(t *testing.T) {
	t.Parallel()

	// One compacted event answers a sibling of each of two recovered calls. It
	// is re-injected once, after the first call that needs it.
	call1 := multiCallEvent("call1", "inv1", 1, "lr1", "sib1")
	call1.LongRunningToolIDs = []string{"lr1"}
	call2 := multiCallEvent("call2", "inv1", 2, "lr2", "sib2")
	call2.LongRunningToolIDs = []string{"lr2"}
	sharedSib := newEvent("sharedSib", "inv1", 4, "user",
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "sib1", Name: "tool_sib1", Response: map[string]any{"result": "ok"}}},
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "sib2", Name: "tool_sib2", Response: map[string]any{"result": "ok"}}},
	)

	events := []*session.Event{
		call1,
		call2,
		responseEvent("ph1", "inv1", 3, "lr1"),
		responseEvent("ph2", "inv1", 3, "lr2"),
		sharedSib,
		compactionEvent("s1", 5, 1, 4, "summary"),
		responseEvent("done1", "inv2", 6, "lr1"),
		responseEvent("done2", "inv3", 7, "lr2"),
	}

	want := []string{"s1", "call1", "sharedSib", "done1", "call2", "done2"}
	if diff := cmp.Diff(want, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyRecoversDistinctSiblingResponsesAcrossReusedSiblingIDs(t *testing.T) {
	t.Parallel()

	// Two parallel calls in separate compactions reuse the sibling ID "sib".
	// Each recovered call gets back the response to its own sibling call.
	call1 := multiCallEvent("call1", "inv1", 1, "lr1", "sib")
	call1.LongRunningToolIDs = []string{"lr1"}
	call2 := multiCallEvent("call2", "inv3", 6, "lr2", "sib")
	call2.LongRunningToolIDs = []string{"lr2"}

	events := []*session.Event{
		call1,
		responseEvent("ph1", "inv1", 2, "lr1"),
		responseEvent("sibRes1", "inv1", 3, "sib"),
		compactionEvent("s1", 4, 1, 3, "sum1"),
		responseEvent("done1", "inv2", 5, "lr1"),
		call2,
		responseEvent("ph2", "inv3", 7, "lr2"),
		responseEvent("sibRes2", "inv3", 8, "sib"),
		compactionEvent("s2", 9, 6, 8, "sum2"),
		responseEvent("done2", "inv4", 10, "lr2"),
	}

	want := []string{"s1", "call1", "sibRes1", "done1", "s2", "call2", "sibRes2", "done2"}
	if diff := cmp.Diff(want, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplySkipsSurvivingSiblingResponseOnRecoveredParallelCall(t *testing.T) {
	t.Parallel()

	// The sibling's own response is still in the prompt, so recovering the
	// parallel call does not add it again.
	call := multiCallEvent("call", "inv1", 1, "lr1", "sib")
	call.LongRunningToolIDs = []string{"lr1"}

	events := []*session.Event{
		call,
		responseEvent("ph1", "inv1", 2, "lr1"),
		compactionEvent("s1", 4, 1, 2, "summary"),
		responseEvent("survivingSib", "inv1", 3, "sib"),
		responseEvent("done1", "inv2", 5, "lr1"),
	}

	if diff := cmp.Diff([]string{"s1", "survivingSib", "call", "done1"}, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyIgnoresUnmatchedResponseAndUnansweredSibling(t *testing.T) {
	t.Parallel()

	// A response with no earlier call stays where it is, and a sibling call
	// that was never answered gets no response.
	call := multiCallEvent("call", "inv1", 1, "lr1", "unansweredSib")
	call.LongRunningToolIDs = []string{"lr1"}

	events := []*session.Event{
		call,
		responseEvent("ph1", "inv1", 2, "lr1"),
		compactionEvent("s1", 3, 1, 2, "summary"),
		responseEvent("unmatched", "inv2", 4, "neverCalled"),
		responseEvent("done1", "inv2", 5, "lr1"),
	}

	if diff := cmp.Diff([]string{"s1", "unmatched", "call", "done1"}, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyRecoversCompactedCallWhenOlderSameIDCallSurvived(t *testing.T) {
	t.Parallel()

	// An older long-running call with ID "shared" and its response survive;
	// a later call that reuses the ID is compacted with its placeholder, and
	// its final response survives. The compacted later call is still recovered.
	oldCall := callEvent("oldCall", "old", 1, "shared")
	oldCall.LongRunningToolIDs = []string{"shared"}
	curCall := callEvent("curCall", "cur", 3, "shared")
	curCall.LongRunningToolIDs = []string{"shared"}

	events := []*session.Event{
		oldCall,
		responseEvent("oldResp", "old", 2, "shared"),
		curCall,
		responseEvent("ph", "cur", 4, "shared"),
		compactionEvent("s1", 5, 3, 4, "summary"),
		responseEvent("done", "cur", 6, "shared"),
	}

	want := []string{"oldCall", "oldResp", "s1", "curCall", "done"}
	if diff := cmp.Diff(want, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplySkipsSiblingReinjectionWhenOlderSiblingResponseSurvived(t *testing.T) {
	t.Parallel()

	// A sibling occurrence has an older response that survived via ExcludedEvents
	// and a newer response that was compacted. Because one response for that
	// occurrence already survived in the prompt, the compacted newer one is not
	// re-injected.
	call := multiCallEvent("call", "inv1", 1, "lr1", "sib")
	call.LongRunningToolIDs = []string{"lr1", "sib"}

	events := []*session.Event{
		call,
		responseEvent("phLR", "inv1", 2, "lr1"),
		responseEvent("sibPh", "inv1", 3, "sib"),
		responseEvent("sibFinal", "inv1", 4, "sib"),
		compactionEvent("s1", 5, 1, 4, "summary", session.EventRef{InvocationID: "inv1", Timestamp: at(3)}),
		responseEvent("doneLR", "inv2", 6, "lr1"),
	}

	want := []string{"s1", "call", "sibPh", "doneLR"}
	if diff := cmp.Diff(want, ids(Apply(events))); diff != "" {
		t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
	}
}

func TestApplyRecoversLongRunningCallAfterCompletedOrdinaryCallReusedID(t *testing.T) {
	t.Parallel()

	// Once a later ordinary call has received its own response, it is closed and
	// does not claim further responses with that ID. A surviving result still
	// recovers the latest earlier long-running call that used the ID.
	oldLR := callEvent("oldLR", "inv1", 2, "shared")
	oldLR.LongRunningToolIDs = []string{"shared"}

	oldLR1 := callEvent("oldLR1", "inv1", 1, "shared")
	oldLR1.LongRunningToolIDs = []string{"shared"}
	oldLR2 := callEvent("oldLR2", "inv2", 3, "shared")
	oldLR2.LongRunningToolIDs = []string{"shared"}

	parallelLR := multiCallEvent("parallelLR", "inv1", 2, "shared", "sib")
	parallelLR.LongRunningToolIDs = []string{"shared"}

	tests := []struct {
		name   string
		events []*session.Event
		want   []string
	}{
		{
			name: "completed ordinary call inside compacted window",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				oldLR,
				responseEvent("ph", "inv1", 3, "shared"),
				callEvent("laterSync", "inv2", 4, "shared"),
				responseEvent("laterResp", "inv2", 5, "shared"),
				compactionEvent("s1", 6, 1, 5, "summary"),
				responseEvent("lrDone", "inv3", 7, "shared"),
			},
			want: []string{"s1", "oldLR", "lrDone"},
		},
		{
			name: "recovers latest earlier long-running call when two preceded completed ordinary call",
			events: []*session.Event{
				oldLR1,
				responseEvent("ph1", "inv1", 2, "shared"),
				oldLR2,
				responseEvent("ph2", "inv2", 4, "shared"),
				callEvent("laterSync", "inv3", 5, "shared"),
				responseEvent("laterResp", "inv3", 6, "shared"),
				compactionEvent("s1", 7, 1, 6, "summary"),
				responseEvent("lrDone", "inv4", 8, "shared"),
			},
			want: []string{"s1", "oldLR2", "lrDone"},
		},
		{
			name: "completed ordinary call surviving after compaction",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				oldLR,
				responseEvent("ph", "inv1", 3, "shared"),
				compactionEvent("s1", 4, 1, 3, "summary"),
				callEvent("laterSync", "inv2", 5, "shared"),
				responseEvent("laterResp", "inv2", 6, "shared"),
				responseEvent("lrDone", "inv3", 7, "shared"),
			},
			want: []string{"s1", "laterSync", "laterResp", "oldLR", "lrDone"},
		},
		{
			name: "surviving long-running call not duplicated after compacted ordinary call",
			events: []*session.Event{
				oldLR,
				responseEvent("ph", "inv1", 3, "shared"),
				callEvent("laterSync", "inv2", 4, "shared"),
				responseEvent("laterResp", "inv2", 5, "shared"),
				compactionEvent("s1", 6, 3, 5, "summary"),
				responseEvent("lrDone", "inv3", 7, "shared"),
			},
			want: []string{"oldLR", "s1", "lrDone"},
		},
		{
			name: "parallel long-running call restores compacted sibling after completed ordinary call",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				parallelLR,
				responseEvent("ph", "inv1", 3, "shared"),
				responseEvent("sibResp", "inv1", 4, "sib"),
				callEvent("laterSync", "inv2", 5, "shared"),
				responseEvent("laterResp", "inv2", 6, "shared"),
				compactionEvent("s1", 7, 1, 6, "summary"),
				responseEvent("lrDone", "inv3", 8, "shared"),
			},
			want: []string{"s1", "parallelLR", "sibResp", "lrDone"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if diff := cmp.Diff(tc.want, ids(Apply(tc.events))); diff != "" {
				t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestApplyOrdinaryCallPausedForAuthOrConfirmationKeepsRerunResponse(t *testing.T) {
	t.Parallel()

	oldLR := callEvent("oldLR", "inv1", 2, "call_0")
	oldLR.LongRunningToolIDs = []string{"call_0"}

	confPh := responseEvent("confPh", "inv2", 6, "call_0")
	confPh.Actions.RequestedToolConfirmations = map[string]toolconfirmation.ToolConfirmation{
		"call_0": {Hint: "approve?"},
	}

	oldSibLR := callEvent("oldSibLR", "inv1", 1, "sib")
	oldSibLR.LongRunningToolIDs = []string{"sib"}
	parallelLR := multiCallEvent("parallelLR", "inv2", 4, "lr1", "sib")
	parallelLR.LongRunningToolIDs = []string{"lr1"}

	tests := []struct {
		name   string
		events []*session.Event
		want   []string
	}{
		{
			name: "auth-paused ordinary call claims its rerun response without recovering earlier long-running call",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				oldLR,
				responseEvent("ph", "inv1", 3, "call_0"),
				compactionEvent("s1", 4, 1, 3, "summary"),
				callEvent("laterAuthCall", "inv2", 5, "call_0"),
				withAuthRequest(responseEvent("authPh", "inv2", 6, "call_0"), "call_0"),
				responseEvent("authRerunDone", "inv2", 7, "call_0"),
			},
			want: []string{"s1", "laterAuthCall", "authPh", "authRerunDone"},
		},
		{
			name: "confirmation-paused ordinary call claims rerun response and closes before later long-running result",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				oldLR,
				responseEvent("ph", "inv1", 3, "call_0"),
				compactionEvent("s1", 4, 1, 3, "summary"),
				callEvent("laterConfCall", "inv2", 5, "call_0"),
				confPh,
				responseEvent("confRerunDone", "inv2", 7, "call_0"),
				responseEvent("lrDone", "inv3", 8, "call_0"),
			},
			want: []string{"s1", "laterConfCall", "confPh", "confRerunDone", "oldLR", "lrDone"},
		},
		{
			name: "separate confirmation event reopens ordinary call for its rerun response",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				oldLR,
				responseEvent("ph", "inv1", 3, "call_0"),
				compactionEvent("s1", 4, 1, 3, "summary"),
				callEvent("laterConfCall", "inv2", 5, "call_0"),
				responseEvent("plainPh", "inv2", 6, "call_0"),
				confirmationEvent("confirmReq", "inv2", 7, "call_0"),
				responseEvent("confRerunDone", "inv2", 8, "call_0"),
			},
			want: []string{"s1", "laterConfCall", "plainPh", "confirmReq", "confRerunDone"},
		},
		{
			name: "auth-paused ordinary sibling keeps its real rerun result over stale placeholder",
			events: []*session.Event{
				oldSibLR,
				responseEvent("oldSibPh", "inv1", 2, "sib"),
				responseEvent("oldSibDone", "inv1", 3, "sib"),
				parallelLR,
				responseEvent("phLR1", "inv2", 5, "lr1"),
				withAuthRequest(responseEvent("sibAuthPh", "inv2", 6, "sib"), "sib"),
				responseEvent("sibRealDone", "inv2", 7, "sib"),
				compactionEvent("s1", 8, 1, 7, "summary"),
				responseEvent("doneLR1", "inv3", 9, "lr1"),
			},
			want: []string{"s1", "parallelLR", "sibRealDone", "doneLR1"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if diff := cmp.Diff(tc.want, ids(Apply(tc.events))); diff != "" {
				t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestApplyDuplicateOrdinaryCallIDsInOneEventKeepsAllOwnResponses(t *testing.T) {
	t.Parallel()

	oldLR := callEvent("oldLR", "inv1", 2, "shared")
	oldLR.LongRunningToolIDs = []string{"shared"}

	dupResp := newEvent("dupResp", "inv2", 6, "user",
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "shared", Name: "tool_shared", Response: map[string]any{"n": 1}}},
		&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "shared", Name: "tool_shared", Response: map[string]any{"n": 2}}},
	)

	tests := []struct {
		name   string
		events []*session.Event
		want   []string
	}{
		{
			name: "two ordinary calls sharing one ID claim both matching response parts",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				oldLR,
				responseEvent("ph", "inv1", 3, "shared"),
				compactionEvent("s1", 4, 1, 3, "summary"),
				multiCallEvent("dupSync", "inv2", 5, "shared", "shared"),
				dupResp,
			},
			want: []string{"s1", "dupSync", "dupResp"},
		},
		{
			name: "later long-running result still recovers earlier long-running call once both ordinary calls finish",
			events: []*session.Event{
				textEvent("a", "inv1", 1, "start"),
				oldLR,
				responseEvent("ph", "inv1", 3, "shared"),
				compactionEvent("s1", 4, 1, 3, "summary"),
				multiCallEvent("dupSync", "inv2", 5, "shared", "shared"),
				dupResp,
				responseEvent("lrDone", "inv3", 7, "shared"),
			},
			want: []string{"s1", "dupSync", "dupResp", "oldLR", "lrDone"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if diff := cmp.Diff(tc.want, ids(Apply(tc.events))); diff != "" {
				t.Errorf("Apply() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
