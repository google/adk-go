// Copyright 2025 Google LLC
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

package shared

import (
	"context"
	"errors"
	"iter"
	"math"
	"reflect"
	"strings"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

// UsageCount is one count from a provider's usage report, under the name the
// provider gives it.
type UsageCount struct {
	Name  string
	Value int64
}

// Reasons [InvalidUsage] reports.
const (
	usageNegative     = "negative"
	usageExceedsInt32 = "exceeds_int32"
)

// InvalidUsage returns the name of the first count no request can have, and
// why: "negative", or "exceeds_int32" for one beyond the int32 genai carries,
// about a thousand times the largest context window. Such a count comes from a
// broken server or proxy. Wrapping or saturating it would hand compaction,
// telemetry and analytics a number they trust, so callers drop the usage
// instead. name is empty when every count is valid, and each then converts to
// int32 exactly.
func InvalidUsage(counts ...UsageCount) (name, reason string) {
	for _, c := range counts {
		switch {
		case c.Value < 0:
			return c.Name, usageNegative
		case c.Value > math.MaxInt32:
			return c.Name, usageExceedsInt32
		}
	}
	return "", ""
}

// TraceInvalidUsage records on the span in ctx that a response's usage was
// dropped because the count name was invalid for reason. Only the name and the
// reason are recorded, never the count, so the event carries no response data.
func TraceInvalidUsage(ctx context.Context, name, reason string) {
	trace.SpanFromContext(ctx).AddEvent("openai.usage_invalid", trace.WithAttributes(
		attribute.String("openai.usage.field", name),
		attribute.String("openai.usage.reason", reason),
	))
}

// SingleErrorSequence is a response sequence that yields err and ends.
func SingleErrorSequence(err error) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(nil, err)
	}
}

// IsEmptyOutput reports whether a conversion failed for want of anything to
// convert, as against something unusable.
func IsEmptyOutput(err error) bool {
	return errors.Is(err, ErrNoOutputItems) || errors.Is(err, ErrNoTextOrToolContent) ||
		errors.Is(err, ErrNoChoices)
}

// CarriesContent reports whether a response holds anything a caller can read.
// An aggregated turn can arrive empty: a streamed function call with no name is
// dropped, and deltas may contribute no part at all.
func CarriesContent(resp *model.LLMResponse) bool {
	return resp != nil && resp.Content != nil && len(resp.Content.Parts) > 0
}

// PartsWithoutCalls splits a turn's parts into those that are not function
// calls, the calls themselves, both in the order they streamed, and the index
// among the kept parts where the first call sat — where the calls the turn ends
// up reporting belong. A turn holding no call reports the index past the last
// part.
func PartsWithoutCalls(content *genai.Content) ([]*genai.Part, []*genai.FunctionCall, int) {
	if content == nil {
		return nil, nil, 0
	}
	kept := make([]*genai.Part, 0, len(content.Parts))
	var calls []*genai.FunctionCall
	at := -1
	for _, part := range content.Parts {
		if part.FunctionCall != nil {
			if at < 0 {
				at = len(kept)
			}
			calls = append(calls, part.FunctionCall)
			continue
		}
		kept = append(kept, part)
	}
	if at < 0 {
		at = len(kept)
	}
	return kept, calls, at
}

// CompletedContentSupersedes reports whether a terminal snapshot can safely
// replace content assembled from stream deltas. Reasoning alone is not a usable
// replacement, and the snapshot must retain all visible text and function calls
// that callers already received from the stream. When allowBoundarySpaces is
// true, the snapshot may add ASCII spaces at text part boundaries.
// When replacement is allowed, reasoning follows the completed response to match
// the blocking path. Streamed thoughts absent from that snapshot are not added
// back; they have already been delivered as partial responses.
func CompletedContentSupersedes(aggregate, completed *genai.Content, allowBoundarySpaces bool) bool {
	if completed == nil {
		return false
	}

	var aggregateText, completedText strings.Builder
	var aggregateCalls, completedCalls []*genai.FunctionCall
	usable := false
	for _, part := range aggregate.Parts {
		if part == nil {
			continue
		}
		if part.Text != "" && !part.Thought {
			aggregateText.WriteString(part.Text)
		}
		if part.FunctionCall != nil {
			aggregateCalls = append(aggregateCalls, part.FunctionCall)
		}
	}
	for _, part := range completed.Parts {
		if part == nil {
			continue
		}
		if part.Text != "" && !part.Thought {
			completedText.WriteString(part.Text)
			usable = true
		}
		if part.FunctionCall != nil {
			completedCalls = append(completedCalls, part.FunctionCall)
			usable = true
		}
	}
	if !usable {
		return false
	}
	streamed, snapshot := aggregateText.String(), completedText.String()
	if !strings.Contains(snapshot, streamed) &&
		(!allowBoundarySpaces || !containsTextWithBoundarySpaces(snapshot, streamed, completed.Parts)) {
		return false
	}

	matched := make([]bool, len(completedCalls))
	for _, aggregateCall := range aggregateCalls {
		found := false
		for i, completedCall := range completedCalls {
			if !matched[i] && reflect.DeepEqual(aggregateCall, completedCall) {
				matched[i] = true
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

// containsTextWithBoundarySpaces looks for the original streamed bytes in the
// snapshot. Runs of ASCII spaces spanning a part boundary can be longer in the
// snapshot, but spaces already present in the stream still have to match.
func containsTextWithBoundarySpaces(snapshot, streamed string, parts []*genai.Part) bool {
	type spaceRun struct{ start, end int }
	var runs []spaceRun
	var offset int
	var previous string
	for _, part := range parts {
		if part == nil || part.Thought || part.Text == "" {
			continue
		}
		if previous != "" {
			start := offset - (len(previous) - len(strings.TrimRight(previous, " ")))
			end := offset + (len(part.Text) - len(strings.TrimLeft(part.Text, " ")))
			if start < end {
				runs = append(runs, spaceRun{start, end})
			}
		}
		previous = part.Text
		offset += len(part.Text)
	}

	// An empty stream would have passed the exact comparison already.
	for start := 0; len(runs) > 0 && start <= len(snapshot)-len(streamed); start++ {
		match := strings.IndexByte(snapshot[start:len(snapshot)-len(streamed)+1], streamed[0])
		if match < 0 {
			break
		}
		start += match
		for len(runs) > 0 && runs[0].end <= start {
			runs = runs[1:]
		}
		pos, rest := start, streamed
		for _, run := range runs {
			// A space-only part can make neighboring runs overlap.
			spaceStart := max(pos, run.start)
			prefix := snapshot[pos:spaceStart]
			tail, ok := strings.CutPrefix(rest, prefix)
			if !ok {
				break
			}
			// The run is contiguous, so keep as many of its spaces as the
			// stream needs, up to the number available.
			spaces := len(tail) - len(strings.TrimLeft(tail, " "))
			rest = tail[min(spaces, run.end-spaceStart):]
			pos = run.end
		}
		if strings.HasPrefix(snapshot[pos:], rest) {
			return true
		}
	}
	return false
}

// AnswerText is the response's text as a caller reads it, thoughts excluded:
// what logprobs have to describe.
func AnswerText(content *genai.Content) string {
	if content == nil {
		return ""
	}
	var text strings.Builder
	for _, part := range content.Parts {
		if part.Thought {
			continue
		}
		text.WriteString(part.Text)
	}
	return text.String()
}

// SinglePartResponse wraps one streamed part as a genai response.
//
// The candidate deliberately carries no finish reason: the aggregator treats any
// non-empty one as terminal, and genai.FinishReasonUnspecified is the non-empty
// string "FINISH_REASON_UNSPECIFIED", so setting it marks every delta the end of
// the turn. generateStream reports the real reason on the final response.
func SinglePartResponse(part *genai.Part) *genai.GenerateContentResponse {
	if part == nil {
		return nil
	}
	return &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role:  string(genai.RoleModel),
					Parts: []*genai.Part{part},
				},
			},
		},
	}
}
