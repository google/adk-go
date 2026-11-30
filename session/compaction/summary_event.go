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

package compaction

import (
	"context"

	"google.golang.org/adk/v2/internal/summaryevent"
	"google.golang.org/adk/v2/session"
)

// NewSummaryEvent returns the event that records result as the summary of
// events: the event the framework builds when a [Summarizer] returns result
// for events. A caller that runs a Summarizer outside a runner uses it to get
// that event, with its author and the range it covers.
//
// The event's Author is "user" and Actions.Compaction is set. Its
// StartTimestamp and EndTimestamp are the earliest and latest timestamps across
// events, whatever their order: a compaction event carrying non-nil
// CompactedContent and non-zero StartTimestamp and EndTimestamp with
// EndTimestamp not before StartTimestamp contributes its [StartTimestamp,
// EndTimestamp] range rather than its own append Timestamp, and every other
// event contributes its Timestamp. CompactedContent has role "model" and holds
// copies of the prose parts of result.Content, with ThoughtSignature cleared.
// A prose part is a non-nil part with non-empty Text that is not a Thought
// and has no FunctionCall, FunctionResponse, ToolCall, ToolResponse,
// ExecutableCode, CodeExecutionResult, FileData or InlineData; any other part
// is dropped whole, even when it has Text. Every element of events must carry
// the same Branch and IsolationScope, which the returned event inherits.
// LLMResponse.UsageMetadata is result.Usage itself, nil when the summarizer
// reported none. ID, InvocationID and Timestamp are filled from the providers
// of [google.golang.org/adk/v2/platform] on ctx, with an invocation ID that
// starts with "e-" and is shared with no covered event.
//
// Once stored, the event stands in for every stored event of any branch in the
// same isolation scope whose Timestamp falls within [StartTimestamp,
// EndTimestamp], whether or not it was in events, and those events leave later
// prompts. The event's Actions.Compaction.ExcludedEvents is empty, because
// NewSummaryEvent sees only events and cannot name the events inside the range
// that were left out. Append the event only when every stored event of any
// branch in that isolation scope and range is either in events or already
// covered by a rolled-up summary in events (stored before that summary and any
// earlier record over the same range it corrects, with Timestamp within that
// summary's non-zero [StartTimestamp, EndTimestamp] where EndTimestamp is not
// before StartTimestamp, carrying non-nil CompactedContent, and not named in
// ExcludedEvents of that summary or any same-range correction). When two
// invocations ran at once on a session, an event of the other invocation can
// sit inside the range even between two adjacent events.
//
// A decline, a result whose Content is nil, returns (nil, nil) whatever events
// holds: nothing was summarized, so there is no event. Otherwise events must
// be non-empty, hold no nil element, and share a single Branch and
// IsolationScope, and result.Content must hold at least one prose part. When
// one of these fails, NewSummaryEvent returns a nil event and a non-nil error,
// because a summary of nothing, one mixing isolation boundaries, or one that
// would replace history with nothing must not be stored. The errors carry no
// sentinel.
//
// NewSummaryEvent does not modify events or result, and the returned event
// shares neither the Content value nor the Parts slice of result.Content. It
// is safe for concurrent use provided nobody modifies events or result
// meanwhile. ctx only supplies the platform providers: it is not checked for
// cancellation, a nil ctx is treated as one without providers, and a context
// without providers gives a random UUID and the current time.
func NewSummaryEvent(ctx context.Context, events []*session.Event, result SummarizeResult) (*session.Event, error) {
	if result.Content == nil {
		return nil, nil
	}
	ev, err := summaryevent.Build(events, result.Content, result.Usage)
	if err != nil {
		return nil, err
	}
	return summaryevent.Stamp(ctx, ev), nil
}
