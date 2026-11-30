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
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

func summaryResult(text string) SummarizeResult {
	return SummarizeResult{Content: genai.NewContentFromText(text, genai.RoleUser)}
}

func helloEvents() []*session.Event {
	return []*session.Event{
		textEvent("e1", "inv1", 1, "Hello"),
		modelTextEvent("e2", "inv1", 2, "Hi there!"),
	}
}

func TestNewSummaryEventBuildsTheStoredSummary(t *testing.T) {
	t.Parallel()

	got, err := NewSummaryEvent(t.Context(), helloEvents(), summaryResult("Summary"))
	if err != nil {
		t.Fatalf("NewSummaryEvent() error = %v", err)
	}
	if got == nil || got.Actions.Compaction == nil || got.Actions.Compaction.CompactedContent == nil {
		t.Fatalf("NewSummaryEvent() = %+v, want an event with a compaction record", got)
	}
	if got.Author != "user" {
		t.Errorf("Author = %q, want %q", got.Author, "user")
	}
	c := got.Actions.Compaction
	if !c.StartTimestamp.Equal(at(1)) || !c.EndTimestamp.Equal(at(2)) {
		t.Errorf("range = [%v, %v], want [%v, %v]", c.StartTimestamp, c.EndTimestamp, at(1), at(2))
	}
	if c.CompactedContent.Role != "model" {
		t.Errorf("CompactedContent.Role = %q, want %q", c.CompactedContent.Role, "model")
	}
	if parts := c.CompactedContent.Parts; len(parts) != 1 || parts[0].Text != "Summary" {
		t.Errorf("CompactedContent.Parts = %+v, want one part with text %q", parts, "Summary")
	}
	if len(c.ExcludedEvents) != 0 {
		t.Errorf("ExcludedEvents = %v, want none", c.ExcludedEvents)
	}
}

func TestNewSummaryEventCarriesUsage(t *testing.T) {
	t.Parallel()

	usage := &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 10, CandidatesTokenCount: 5}
	res := summaryResult("Summary")
	res.Usage = usage
	got, err := NewSummaryEvent(t.Context(), helloEvents(), res)
	if err != nil || got == nil {
		t.Fatalf("NewSummaryEvent() = %v, %v, want an event", got, err)
	}
	if u := got.LLMResponse.UsageMetadata; u != usage || u.PromptTokenCount != 10 || u.CandidatesTokenCount != 5 {
		t.Errorf("UsageMetadata = %+v, want the result's usage (10 prompt, 5 candidates)", u)
	}

	got, err = NewSummaryEvent(t.Context(), helloEvents(), summaryResult("Summary"))
	if err != nil || got == nil {
		t.Fatalf("NewSummaryEvent() without usage = %v, %v, want an event", got, err)
	}
	if u := got.LLMResponse.UsageMetadata; u != nil {
		t.Errorf("UsageMetadata = %+v, want nil when the result reports none", u)
	}
}

func TestNewSummaryEventRange(t *testing.T) {
	t.Parallel()

	inverted := compactionEvent("c", 5, 2, 1, "inverted")
	tests := []struct {
		name       string
		events     []*session.Event
		start, end time.Time
	}{
		{
			name: "out of order",
			events: []*session.Event{
				textEvent("e1", "inv1", 4, "a"),
				modelTextEvent("e2", "inv1", 1, "b"),
			},
			start: at(1),
			end:   at(4),
		},
		{
			name: "widened by a rolled-up summary",
			events: []*session.Event{
				textEvent("e1", "inv1", 5, "a"),
				compactionEvent("c", 6, 2, 12, "prior"),
				modelTextEvent("e2", "inv1", 8, "b"),
			},
			start: at(2),
			end:   at(12),
		},
		{
			name: "widened by a rolled-up summary of a single timestamp",
			events: []*session.Event{
				compactionEvent("c", 5, 1, 1, "prior"),
				modelTextEvent("e1", "inv1", 8, "b"),
			},
			start: at(1),
			end:   at(8),
		},
		{
			name: "an inverted compaction range does not widen it",
			events: []*session.Event{
				textEvent("e1", "inv1", 4, "a"),
				inverted,
				modelTextEvent("e2", "inv1", 7, "b"),
			},
			start: at(4),
			end:   at(7),
		},
		{
			name: "stored compaction event uses its range instead of its own timestamp",
			events: []*session.Event{
				compactionEvent("c", 100, 1, 5, "prior"),
				modelTextEvent("e6", "inv2", 6, "b"),
			},
			start: at(1),
			end:   at(6),
		},
		{
			name: "single stored compaction event uses its covered range",
			events: []*session.Event{
				compactionEvent("c", 100, 1, 5, "prior"),
			},
			start: at(1),
			end:   at(5),
		},
		{
			name: "compaction event with zero range bounds does not pull start to zero",
			events: []*session.Event{
				textEvent("e1", "inv1", 4, "a"),
				{
					ID:        "c-zero",
					Author:    "user",
					Timestamp: at(5),
					Actions: session.EventActions{
						Compaction: &session.EventCompaction{
							CompactedContent: genai.NewContentFromText("prior", genai.RoleModel),
						},
					},
				},
				modelTextEvent("e2", "inv1", 7, "b"),
			},
			start: at(4),
			end:   at(7),
		},
		{
			name: "contentless compaction event does not widen range",
			events: []*session.Event{
				textEvent("e1", "inv1", 4, "a"),
				{
					ID:        "c-empty",
					Author:    "user",
					Timestamp: at(5),
					Actions: session.EventActions{
						Compaction: &session.EventCompaction{
							StartTimestamp: at(1),
							EndTimestamp:   at(12),
						},
					},
				},
				modelTextEvent("e2", "inv1", 7, "b"),
			},
			start: at(4),
			end:   at(7),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := NewSummaryEvent(t.Context(), tc.events, summaryResult("Summary"))
			if err != nil || got == nil || got.Actions.Compaction == nil {
				t.Fatalf("NewSummaryEvent() = %+v, %v, want an event with a compaction record", got, err)
			}
			c := got.Actions.Compaction
			if !c.StartTimestamp.Equal(tc.start) || !c.EndTimestamp.Equal(tc.end) {
				t.Errorf("range = [%v, %v], want [%v, %v]", c.StartTimestamp, c.EndTimestamp, tc.start, tc.end)
			}
		})
	}
}

func TestNewSummaryEventInheritsBranchAndIsolationScope(t *testing.T) {
	t.Parallel()

	events := helloEvents()
	events[0].Branch, events[0].IsolationScope = "root.sub", "task-1"
	events[1].Branch, events[1].IsolationScope = "root.sub", "task-1"

	got, err := NewSummaryEvent(t.Context(), events, summaryResult("Summary"))
	if err != nil || got == nil {
		t.Fatalf("NewSummaryEvent() = %v, %v, want an event", got, err)
	}
	if got.Branch != "root.sub" || got.IsolationScope != "task-1" {
		t.Errorf("Branch, IsolationScope = %q, %q, want %q, %q", got.Branch, got.IsolationScope, "root.sub", "task-1")
	}
}

func TestNewSummaryEventStampsIdentity(t *testing.T) {
	t.Parallel()

	t.Run("providers on a canceled context", func(t *testing.T) {
		t.Parallel()
		uuids := []string{"uuid-1", "uuid-2"}
		var mu sync.Mutex
		ctx := platform.WithUUIDProvider(t.Context(), func() string {
			mu.Lock()
			defer mu.Unlock()
			id := uuids[0]
			uuids = uuids[1:]
			return id
		})
		ctx = platform.WithTimeProvider(ctx, func() time.Time { return at(99) })
		ctx, cancel := context.WithCancel(ctx)
		cancel()

		got, err := NewSummaryEvent(ctx, helloEvents(), summaryResult("Summary"))
		if err != nil || got == nil {
			t.Fatalf("NewSummaryEvent() = %v, %v, want an event", got, err)
		}
		if got.ID != "uuid-1" || got.InvocationID != "e-uuid-2" || !got.Timestamp.Equal(at(99)) {
			t.Errorf("ID, InvocationID, Timestamp = %q, %q, %v, want %q, %q, %v", got.ID, got.InvocationID, got.Timestamp, "uuid-1", "e-uuid-2", at(99))
		}
	})

	t.Run("nil context", func(t *testing.T) {
		t.Parallel()
		var nilCtx context.Context
		got, err := NewSummaryEvent(nilCtx, helloEvents(), summaryResult("Summary"))
		if err != nil || got == nil {
			t.Fatalf("NewSummaryEvent(nil, ...) = %v, %v, want an event", got, err)
		}
		if got.ID == "" || !strings.HasPrefix(got.InvocationID, "e-") || got.InvocationID == "e-" || got.Timestamp.IsZero() {
			t.Errorf("ID, InvocationID, Timestamp = %q, %q, %v, want a random ID, an \"e-\" invocation ID and the current time", got.ID, got.InvocationID, got.Timestamp)
		}
	})

	t.Run("two calls give two identities", func(t *testing.T) {
		t.Parallel()
		first, err1 := NewSummaryEvent(t.Context(), helloEvents(), summaryResult("Summary"))
		second, err2 := NewSummaryEvent(t.Context(), helloEvents(), summaryResult("Summary"))
		if err1 != nil || err2 != nil || first == nil || second == nil {
			t.Fatalf("NewSummaryEvent() errors = %v, %v, want two events", err1, err2)
		}
		if first.ID == second.ID || first.InvocationID == second.InvocationID {
			t.Errorf("IDs %q, %q and invocation IDs %q, %q, want each pair distinct", first.ID, second.ID, first.InvocationID, second.InvocationID)
		}
	})
}

func TestNewSummaryEventDecline(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		events []*session.Event
		result SummarizeResult
	}{
		{name: "zero result with events", events: helloEvents(), result: SummarizeResult{}},
		{name: "zero result with nil events", events: nil, result: SummarizeResult{}},
		{name: "zero result with an empty slice", events: []*session.Event{}, result: SummarizeResult{}},
		{name: "zero result with a nil element", events: []*session.Event{nil}, result: SummarizeResult{}},
		{
			name:   "decline carrying usage",
			events: helloEvents(),
			result: SummarizeResult{Usage: &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 12}},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := NewSummaryEvent(t.Context(), tc.events, tc.result)
			if got != nil || err != nil {
				t.Errorf("NewSummaryEvent() = %+v, %v, want nil, nil for a decline", got, err)
			}
		})
	}
}

func TestNewSummaryEventRejectsBadInput(t *testing.T) {
	t.Parallel()

	prose := genai.NewContentFromText("Summary", genai.RoleModel)
	only := func(p *genai.Part) SummarizeResult {
		return SummarizeResult{Content: &genai.Content{Role: "model", Parts: []*genai.Part{p}}}
	}
	tests := []struct {
		name   string
		events []*session.Event
		result SummarizeResult
	}{
		{name: "nil events", events: nil, result: SummarizeResult{Content: prose}},
		{name: "empty events", events: []*session.Event{}, result: SummarizeResult{Content: prose}},
		{name: "a single nil event", events: []*session.Event{nil}, result: SummarizeResult{Content: prose}},
		{
			name:   "a nil event after a valid one",
			events: []*session.Event{textEvent("a", "inv1", 1, "hi"), nil},
			result: SummarizeResult{Content: prose},
		},
		{name: "content without parts", events: helloEvents(), result: SummarizeResult{Content: &genai.Content{Role: "model"}}},
		{name: "only a nil part", events: helloEvents(), result: only(nil)},
		{name: "only an empty text part", events: helloEvents(), result: only(&genai.Part{Text: ""})},
		{name: "only a thought", events: helloEvents(), result: only(&genai.Part{Text: "thinking", Thought: true})},
		{
			name:   "only a function call with text",
			events: helloEvents(),
			result: only(&genai.Part{Text: "calling", FunctionCall: &genai.FunctionCall{Name: "f"}}),
		},
		{
			name:   "only a tool call with text",
			events: helloEvents(),
			result: only(&genai.Part{Text: "tool call", ToolCall: &genai.ToolCall{ID: "tc1"}}),
		},
		{
			name:   "only a tool response with text",
			events: helloEvents(),
			result: only(&genai.Part{Text: "tool resp", ToolResponse: &genai.ToolResponse{ID: "tr1"}}),
		},
		{
			name: "mixed branches",
			events: func() []*session.Event {
				evs := helloEvents()
				evs[0].Branch = "root"
				evs[1].Branch = "root.sub"
				return evs
			}(),
			result: SummarizeResult{Content: prose},
		},
		{
			name: "mixed isolation scopes",
			events: func() []*session.Event {
				evs := helloEvents()
				evs[0].IsolationScope = ""
				evs[1].IsolationScope = "task-2"
				return evs
			}(),
			result: SummarizeResult{Content: prose},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := NewSummaryEvent(t.Context(), tc.events, tc.result)
			if got != nil || err == nil {
				t.Errorf("NewSummaryEvent() = %+v, %v, want nil and an error", got, err)
			}
		})
	}

	t.Run("concurrent calls on shared inputs", func(t *testing.T) {
		t.Parallel()
		events := helloEvents()
		res := summaryResult("Summary")
		var wg sync.WaitGroup
		for range 16 {
			wg.Go(func() {
				got, err := NewSummaryEvent(t.Context(), events, res)
				if err != nil || got == nil || got.Author != "user" || got.Actions.Compaction == nil ||
					got.Actions.Compaction.CompactedContent.Parts[0].Text != "Summary" {
					t.Errorf("NewSummaryEvent() = %+v, %v, want the summary event", got, err)
				}
			})
		}
		wg.Wait()
	})
}
