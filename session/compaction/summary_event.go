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
// StartTimestamp and EndTimestamp are the earliest and latest Timestamp among
// events, whatever their order, widened to the StartTimestamp and
// EndTimestamp of any compaction event among them whose EndTimestamp is not
// before its StartTimestamp. CompactedContent has role "model" and holds
// copies of the prose parts of result.Content, with ThoughtSignature cleared.
// A prose part is a non-nil part with non-empty Text that is not a Thought
// and has no FunctionCall, FunctionResponse, ToolCall, ToolResponse,
// ExecutableCode, CodeExecutionResult, FileData or InlineData; any other part
// is dropped whole, even when it has Text. Branch and IsolationScope are those
// of events[0]. LLMResponse.UsageMetadata is result.Usage itself, nil when the
// summarizer reported none. ID, InvocationID and Timestamp are filled from the
// providers of [google.golang.org/adk/v2/platform] on ctx, with an invocation
// ID that starts with "e-" and is shared with no covered event.
//
// Once stored, the event stands in for every stored event whose Timestamp
// falls within [StartTimestamp, EndTimestamp], whether or not it was in
// events, and those events leave later prompts. The event's
// Actions.Compaction.ExcludedEvents is empty, because NewSummaryEvent sees
// only events and cannot name the events inside the range that were left out.
// Append the event only when every stored event in that range is in events.
// When two invocations ran at once on a session, an event of the other
// invocation can sit inside the range even between two adjacent events.
//
// A decline, a result whose Content is nil, returns (nil, nil) whatever events
// holds: nothing was summarized, so there is no event. Otherwise events must
// be non-empty and hold no nil element, and result.Content must hold at least
// one prose part. When one of these fails, NewSummaryEvent returns a nil event
// and a non-nil error, because a summary of nothing, or one that would replace
// history with nothing, must not be stored. The errors carry no sentinel.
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
