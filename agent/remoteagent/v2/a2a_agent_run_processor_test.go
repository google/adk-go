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

package remoteagent

import (
	"fmt"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/a2ainternal"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

func TestA2AAgentRunProcessor_aggregatePartial(t *testing.T) {
	t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "")
	type updateFlags struct {
		append    bool
		lastChunk bool
	}
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	newArtifactUpdate := func(aid a2a.ArtifactID, flags updateFlags, text string) *a2a.TaskArtifactUpdateEvent {
		return &a2a.TaskArtifactUpdateEvent{
			TaskID:    task.ID,
			ContextID: task.ContextID,
			Artifact:  &a2a.Artifact{ID: aid, Parts: a2a.ContentParts{a2a.NewTextPart(text)}},
			LastChunk: flags.lastChunk,
			Append:    flags.append,
		}
	}

	newPartialEvent := func(text string) *session.Event {
		return &session.Event{LLMResponse: model.LLMResponse{
			Partial: true,
			Content: genai.NewContentFromText(text, genai.RoleModel),
		}}
	}
	newCompletedEvent := func(parts ...*genai.Part) *session.Event {
		e := &session.Event{LLMResponse: model.LLMResponse{TurnComplete: true}}
		if len(parts) > 0 {
			e.Content = genai.NewContentFromParts(parts, genai.RoleModel)
		}
		return e
	}
	newEvent := func(parts ...*genai.Part) *session.Event {
		e := &session.Event{LLMResponse: model.LLMResponse{Partial: false}}
		if len(parts) > 0 {
			e.Content = genai.NewContentFromParts(parts, genai.RoleModel)
		}
		return e
	}
	newThoughtUpdate := func(text string) *a2a.TaskArtifactUpdateEvent {
		p := a2a.NewTextPart(text)
		p.SetMeta(adka2a.ToA2AMetaKey("thought"), true)
		return a2a.NewArtifactUpdateEvent(task, "a1", p)
	}
	newPartialThoughtEvent := func(text string) *session.Event {
		return &session.Event{LLMResponse: model.LLMResponse{
			Partial: true,
			Content: &genai.Content{Parts: []*genai.Part{{Thought: true, Text: text}}, Role: genai.RoleModel},
		}}
	}
	withADKPartial := func(event *a2a.TaskArtifactUpdateEvent, partial bool) *a2a.TaskArtifactUpdateEvent {
		event.Metadata = map[string]any{adka2a.ToA2AMetaKey("partial"): partial}
		return event
	}

	aid1, aid2 := a2a.NewArtifactID(), a2a.NewArtifactID()
	tests := []struct {
		name       string
		events     []a2a.Event
		wantEvents []*session.Event
	}{
		{
			name: "do not aggregate when ADK events",
			events: []a2a.Event{
				withADKPartial(a2a.NewArtifactUpdateEvent(task, aid1, a2a.NewTextPart("Hel")), true),
				withADKPartial(a2a.NewArtifactUpdateEvent(task, aid1, a2a.NewTextPart("lo")), true),
				withADKPartial(a2a.NewArtifactUpdateEvent(task, aid1, a2a.NewTextPart("Hello")), false),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("Hel"),
				newPartialEvent("lo"),
				newEvent(genai.NewPartFromText("Hello")),
				newCompletedEvent(),
			},
		},
		{
			name: "aggregation reset by final snapshot",
			events: []a2a.Event{
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("ignore me")),
				&a2a.Task{
					ID:        task.ID,
					Artifacts: []*a2a.Artifact{{Parts: a2a.ContentParts{a2a.NewTextPart("done")}}},
					Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
				},
			},
			wantEvents: []*session.Event{
				newPartialEvent("ignore me"),
				newCompletedEvent(genai.NewPartFromText("done")),
			},
		},
		{
			name: "aggregation reset by non-final snapshot",
			events: []a2a.Event{
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("foo")),
				&a2a.Task{ID: task.ID},
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("bar")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("foo"),
				newPartialEvent("bar"),
				newEvent(genai.NewPartFromText("bar")),
				newCompletedEvent(),
			},
		},
		{
			name: "[append=true, lastChunk=false] emit aggregated on final status",
			events: []a2a.Event{
				newArtifactUpdate(aid1, updateFlags{append: true}, "Hel"),
				newArtifactUpdate(aid1, updateFlags{append: true}, "lo"),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("Hel"),
				newPartialEvent("lo"),
				newEvent(genai.NewPartFromText("Hello")),
				newCompletedEvent(),
			},
		},
		{
			name: "[append=true, lastChunk=false] emit multiple aggregated on final status",
			events: []a2a.Event{
				newArtifactUpdate(aid1, updateFlags{append: true}, "Foo"),
				newArtifactUpdate(aid2, updateFlags{append: true}, "Bar"),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("Foo"),
				newPartialEvent("Bar"),
				newEvent(genai.NewPartFromText("Foo")),
				newEvent(genai.NewPartFromText("Bar")),
				newCompletedEvent(),
			},
		},
		{
			name: "last updated aggregation is emitted last",
			events: []a2a.Event{
				newArtifactUpdate(aid1, updateFlags{append: true}, "Foo"),
				newArtifactUpdate(aid2, updateFlags{append: true}, "Bar"),
				newArtifactUpdate(aid1, updateFlags{append: true}, "Baz"),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("Foo"),
				newPartialEvent("Bar"),
				newPartialEvent("Baz"),
				newEvent(genai.NewPartFromText("Bar")),
				newEvent(genai.NewPartFromText("FooBaz")),
				newCompletedEvent(),
			},
		},
		{
			name: "[append=true, lastChunk=true] results in partial followed by non-partial",
			events: []a2a.Event{
				newArtifactUpdate(aid1, updateFlags{append: true}, "Hel"),
				newArtifactUpdate(aid1, updateFlags{append: true, lastChunk: true}, "lo"),
				newArtifactUpdate(aid2, updateFlags{append: true}, "bar"),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("Hel"),
				newPartialEvent("lo"),
				newEvent(genai.NewPartFromText("Hello")),
				newPartialEvent("bar"),
				newEvent(genai.NewPartFromText("bar")),
				newCompletedEvent(),
			},
		},
		{
			name: "[append=false, lastChunk=true] results in non-partial",
			events: []a2a.Event{
				newArtifactUpdate(aid1, updateFlags{append: true}, "Hel"),
				newArtifactUpdate(aid1, updateFlags{append: false, lastChunk: true}, "Hello"),
				newArtifactUpdate(aid2, updateFlags{append: true}, "bar"),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("Hel"),
				newEvent(genai.NewPartFromText("Hello")),
				newPartialEvent("bar"),
				newEvent(genai.NewPartFromText("bar")),
				newCompletedEvent(),
			},
		},
		{
			name: "[append=false, lastChunk=true] as first event non-partial",
			events: []a2a.Event{
				newArtifactUpdate(aid1, updateFlags{append: false, lastChunk: true}, "Hello"),
				newArtifactUpdate(aid2, updateFlags{append: true}, "bar"),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newEvent(genai.NewPartFromText("Hello")),
				newPartialEvent("bar"),
				newEvent(genai.NewPartFromText("bar")),
				newCompletedEvent(),
			},
		},
		{
			name: "[append=false, lastChunk=false] resets aggregation",
			events: []a2a.Event{
				newArtifactUpdate(aid1, updateFlags{append: true}, "Foo"),
				newArtifactUpdate(aid1, updateFlags{append: false}, "Bar"),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("Foo"),
				newPartialEvent("Bar"),
				newEvent(genai.NewPartFromText("Bar")),
				newCompletedEvent(),
			},
		},
		{
			name: "thoughts aggregation",
			events: []a2a.Event{
				func() *a2a.TaskArtifactUpdateEvent {
					p := a2a.NewTextPart("thinking...")
					p.SetMeta(adka2a.ToA2AMetaKey("thought"), true)
					return a2a.NewArtifactUpdateEvent(task, "a1", p)
				}(),
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("done")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				{LLMResponse: model.LLMResponse{
					Partial: true,
					Content: &genai.Content{Parts: []*genai.Part{{Thought: true, Text: "thinking..."}}, Role: genai.RoleModel},
				}},
				newPartialEvent("done"),
				newEvent(
					&genai.Part{Thought: true, Text: "thinking..."},
					&genai.Part{Text: "done"},
				),
				newCompletedEvent(),
			},
		},
		{
			name: "interleaved thought and text",
			events: []a2a.Event{
				a2a.NewArtifactUpdateEvent(task, "a1", &a2a.Part{
					Content:  a2a.Text("thinking1"),
					Metadata: map[string]any{adka2a.ToA2AMetaKey("thought"): true},
				}),
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("text1")),
				a2a.NewArtifactUpdateEvent(task, "a1", &a2a.Part{
					Content:  a2a.Text("thinking2"),
					Metadata: map[string]any{adka2a.ToA2AMetaKey("thought"): true},
				}),
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("text2")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				{LLMResponse: model.LLMResponse{
					Partial: true,
					Content: &genai.Content{Parts: []*genai.Part{{Thought: true, Text: "thinking1"}}, Role: genai.RoleModel},
				}},
				newPartialEvent("text1"),
				{LLMResponse: model.LLMResponse{
					Partial: true,
					Content: &genai.Content{Parts: []*genai.Part{{Thought: true, Text: "thinking2"}}, Role: genai.RoleModel},
				}},
				newPartialEvent("text2"),
				newEvent(
					&genai.Part{Thought: true, Text: "thinking1"},
					&genai.Part{Text: "text1"},
					&genai.Part{Thought: true, Text: "thinking2"},
					&genai.Part{Text: "text2"},
				),
				newCompletedEvent(),
			},
		},
		{
			name: "thought and text each streamed in several chunks",
			events: []a2a.Event{
				newThoughtUpdate("think"),
				newThoughtUpdate("ing"),
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("Hel")),
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("lo")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialThoughtEvent("think"),
				newPartialThoughtEvent("ing"),
				newPartialEvent("Hel"),
				newPartialEvent("lo"),
				newEvent(
					&genai.Part{Thought: true, Text: "thinking"},
					&genai.Part{Text: "Hello"},
				),
				newCompletedEvent(),
			},
		},
		{
			name: "text streamed in several chunks around inline bytes",
			events: []a2a.Event{
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("Hel")),
				a2a.NewArtifactUpdateEvent(task, "a1", &a2a.Part{Content: a2a.Raw("png"), MediaType: "image/png"}),
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("lo")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("Hel"),
				{LLMResponse: model.LLMResponse{
					Partial: true,
					Content: genai.NewContentFromParts([]*genai.Part{{InlineData: &genai.Blob{Data: []byte("png"), MIMEType: "image/png"}}}, genai.RoleModel),
				}},
				newPartialEvent("lo"),
				newEvent(
					&genai.Part{Text: "Hel"},
					&genai.Part{InlineData: &genai.Blob{Data: []byte("png"), MIMEType: "image/png"}},
					&genai.Part{Text: "lo"},
				),
				newCompletedEvent(),
			},
		},
		{
			name: "text streamed in several chunks around a file part",
			events: []a2a.Event{
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("Hel")),
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("lo")),
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewFileURLPart("gs://bucket/chart.png", "image/png")),
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("wor")),
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("ld")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("Hel"),
				newPartialEvent("lo"),
				// The default file URI policy turns the file part into text,
				// which aggregates with the text around it.
				newPartialEvent(`[File reference not loaded: name="", mime="image/png"]`),
				newPartialEvent("wor"),
				newPartialEvent("ld"),
				newEvent(
					&genai.Part{Text: `Hello[File reference not loaded: name="", mime="image/png"]world`},
				),
				newCompletedEvent(),
			},
		},
		{
			name: "long-running calls streamed in chunks of a task waiting for input stay long-running",
			events: []a2a.Event{
				a2a.NewArtifactUpdateEvent(task, "a1", newLongRunningCallPart(t, "c1")),
				a2a.NewArtifactUpdateEvent(task, "a1", newLongRunningCallPart(t, "c2")),
				newFinalStatusUpdate(task, a2a.TaskStateInputRequired),
			},
			wantEvents: []*session.Event{
				{LLMResponse: model.LLMResponse{Partial: true, Content: callContent("c1")}, LongRunningToolIDs: []string{"c1"}},
				{LLMResponse: model.LLMResponse{Partial: true, Content: callContent("c2")}, LongRunningToolIDs: []string{"c2"}},
				{LLMResponse: model.LLMResponse{Content: callContent("c1", "c2")}, LongRunningToolIDs: []string{"c1", "c2"}},
				newCompletedEvent(),
			},
		},
		{
			name: "long-running calls streamed in chunks of a completed task await no answer",
			events: []a2a.Event{
				a2a.NewArtifactUpdateEvent(task, "a1", newLongRunningCallPart(t, "c1")),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				{LLMResponse: model.LLMResponse{Partial: true, Content: callContent("c1")}, LongRunningToolIDs: []string{"c1"}},
				newEvent(callContent("c1").Parts...),
				newCompletedEvent(),
			},
		},
		{
			name: "long-running calls closed by their last chunk stay long-running",
			events: []a2a.Event{
				a2a.NewArtifactUpdateEvent(task, "a1", newLongRunningCallPart(t, "c1")),
				func() a2a.Event {
					ev := a2a.NewArtifactUpdateEvent(task, "a1", newLongRunningCallPart(t, "c2"))
					ev.Append, ev.LastChunk = true, true
					return ev
				}(),
				newFinalStatusUpdate(task, a2a.TaskStateInputRequired),
			},
			wantEvents: []*session.Event{
				{LLMResponse: model.LLMResponse{Partial: true, Content: callContent("c1")}, LongRunningToolIDs: []string{"c1"}},
				{LLMResponse: model.LLMResponse{Partial: true, Content: callContent("c2")}, LongRunningToolIDs: []string{"c2"}},
				{LLMResponse: model.LLMResponse{Content: callContent("c1", "c2")}, LongRunningToolIDs: []string{"c1", "c2"}},
				newCompletedEvent(),
			},
		},
		{
			name: "chunks flushed by a final status are not flushed again",
			events: []a2a.Event{
				a2a.NewArtifactUpdateEvent(task, "a1", a2a.NewTextPart("Hello")),
				newFinalStatusUpdate(task, a2a.TaskStateInputRequired),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted),
			},
			wantEvents: []*session.Event{
				newPartialEvent("Hello"),
				newEvent(&genai.Part{Text: "Hello"}),
				newCompletedEvent(),
				newCompletedEvent(),
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			agnt := utils.Must(agent.New(agent.Config{Name: "test"}))
			ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
				Agent: agnt,
			})

			p := newRunProcessor(A2AConfig{}, nil)
			var gotEvents []*session.Event

			for _, event := range tc.events {
				adkEvent, err := adka2a.ToSessionEvent(ctx, event)
				if err != nil {
					t.Fatalf("ToSessionEvent failed: %v", err)
				}

				if adkEvent == nil {
					// Handle Task snapshot resetting aggregation even if it doesn't produce an event
					if _, ok := event.(*a2a.Task); ok {
						p.aggregatePartial(ctx, event, nil)
					}
					continue
				}

				gotEvents = append(gotEvents, p.aggregatePartial(ctx, event, adkEvent)...)
			}
			opts := []cmp.Option{
				cmpopts.IgnoreFields(session.Event{}, "ID", "Timestamp", "InvocationID", "Author", "Branch", "CustomMetadata", "Actions"),
			}
			if diff := cmp.Diff(tc.wantEvents, gotEvents, opts...); diff != "" {
				t.Errorf("mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// streamedTextEvents returns n partial events of one text part each, the shape
// a remote agent's streamed reply arrives in.
func streamedTextEvents(n int) []*session.Event {
	events := make([]*session.Event, n)
	for i := range events {
		events[i] = &session.Event{LLMResponse: model.LLMResponse{
			Partial: true,
			Content: genai.NewContentFromText(strings.Repeat("x", 200), genai.RoleModel),
		}}
	}
	return events
}

func TestA2AAgentRunProcessor_updateAggregationDoesNotRecopyText(t *testing.T) {
	const chunks = 1000
	events := streamedTextEvents(chunks)
	allocs := testing.AllocsPerRun(10, func() {
		p := newRunProcessor(A2AConfig{}, nil)
		agg := &artifactAggregation{}
		for _, ev := range events {
			p.updateAggregation("a1", agg, ev)
		}
	})
	// Appending through a builder grows its buffer a logarithmic number of
	// times. Recopying the text on every chunk allocates at least once per
	// chunk.
	if allocs >= chunks/10 {
		t.Errorf("aggregating %d chunks made %.0f allocations, want fewer than %d", chunks, allocs, chunks/10)
	}
}

func BenchmarkA2AAgentRunProcessor_updateAggregation(b *testing.B) {
	for _, chunks := range []int{15, 90, 500} {
		events := streamedTextEvents(chunks)
		b.Run(fmt.Sprintf("chunks=%d", chunks), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				p := newRunProcessor(A2AConfig{}, nil)
				agg := &artifactAggregation{}
				for _, ev := range events {
					p.updateAggregation("a1", agg, ev)
				}
			}
		})
	}
}

// newLongRunningCallPart returns the A2A part an ADK peer sends for a
// long-running call with the given ID.
func newLongRunningCallPart(t *testing.T, id string) *a2a.Part {
	t.Helper()
	part := &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: "approve"}}
	converted, err := adka2a.ToA2APart(part, []string{id})
	if err != nil {
		t.Fatalf("ToA2APart() error = %v", err)
	}
	return converted
}

// callContent returns the model content holding one call per ID.
func callContent(ids ...string) *genai.Content {
	content := &genai.Content{Role: genai.RoleModel}
	for _, id := range ids {
		content.Parts = append(content.Parts, &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: "approve"}})
	}
	return content
}

func TestA2AAgentRunProcessorKeepsFailureSeparate(t *testing.T) {
	processor := newRunProcessor(A2AConfig{}, nil)
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	update := a2a.NewArtifactEvent(task, a2a.NewTextPart("report output"))
	update.Append, update.LastChunk = true, true
	ordinaryPart := genai.NewPartFromText("report output")
	base := &session.Event{LLMResponse: model.LLMResponse{
		ErrorMessage: "report incomplete",
		Content:      genai.NewContentFromParts([]*genai.Part{ordinaryPart}, genai.RoleModel),
	}}
	ctx := a2ainternal.WithFailureTracking(t.Context())
	marked := withFailureProvenance(ctx, base)
	if a2ainternal.FailureFor(ctx, marked) == nil || a2ainternal.FailureFor(ctx, base) != nil {
		t.Fatal("want a relayed failure marker on the outbound copy only")
	}
	if marked.ErrorMessage != base.ErrorMessage || marked.Content != base.Content {
		t.Fatal("marking a failure should preserve the original local response")
	}
	if got := processor.aggregatePartial(icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{}), update, marked); len(got) != 1 || got[0] != marked {
		t.Fatal("failed artifact must not be aggregated as a successful response")
	}
	if len(processor.aggregations) != 0 {
		t.Fatal("failed artifact unexpectedly entered the aggregation buffer")
	}
}
