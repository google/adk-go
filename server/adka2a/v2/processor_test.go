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

package adka2a

import (
	"context"
	"errors"
	"log/slog"
	"strings"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/log"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

func modelResponseFromParts(parts ...*genai.Part) model.LLMResponse {
	return model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: parts}}
}

func modelPartialResponseFromParts(parts ...*genai.Part) model.LLMResponse {
	resp := modelResponseFromParts(parts...)
	resp.Partial = true
	return resp
}

func newNonPartialArtifactEvent(task *a2a.Task, parts ...*a2a.Part) *a2a.TaskArtifactUpdateEvent {
	ev := a2a.NewArtifactEvent(task, parts...)
	// It is important for events to be explicitly marked as ADK partial or non-partial.
	// This signals to consumers that the remote agent is running its own aggregation logic.
	ev.Metadata = map[string]any{metadataPartialKey: false}
	return ev
}

func newNonPartialArtifactUpdateEvent(task *a2a.Task, parts ...*a2a.Part) *a2a.TaskArtifactUpdateEvent {
	ev := newNonPartialArtifactEvent(task, parts...)
	ev.Append = true
	return ev
}

func newDiscardPartialArtifactUpdate(task *a2a.Task) *a2a.TaskArtifactUpdateEvent {
	ev := newLegacyPartialArtifactUpdate(task, "", []*a2a.Part{a2a.NewDataPart(map[string]any{})})
	ev.LastChunk = true
	return ev
}

func newFinalStatusUpdate(task *a2a.Task, state a2a.TaskState, msg *a2a.Message) *a2a.TaskStatusUpdateEvent {
	return a2a.NewStatusUpdateEvent(task, state, msg)
}

func TestEventProcessor_Process(t *testing.T) {
	artifactIDPlaceholder := a2a.NewArtifactID()
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}

	testCases := []struct {
		name      string
		events    []*session.Event
		processed []*a2a.TaskArtifactUpdateEvent
		terminal  []a2a.Event
	}{
		{
			name: "skip if no response",
			events: []*session.Event{
				{ID: "125", InvocationID: "345"},
				{ID: "127", InvocationID: "345", Branch: "b", Author: "a"},
			},
			terminal: []a2a.Event{newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil)},
		},
		{
			name: "skip if no content parts",
			events: []*session.Event{
				{LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel}}},
				{LLMResponse: model.LLMResponse{Interrupted: true}},
			},
			terminal: []a2a.Event{newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil)},
		},
		{
			name: "multi-part artifact update",
			events: []*session.Event{{
				LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello"), genai.NewPartFromText(", world!")),
			}},
			processed: []*a2a.TaskArtifactUpdateEvent{
				newNonPartialArtifactEvent(task, a2a.NewTextPart("Hello"), a2a.NewTextPart(", world!")),
			},
			terminal: []a2a.Event{newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil)},
		},
		{
			name: "multiple artifact updates",
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromExecutableCode("get_the_answer()", genai.LanguagePython))},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromCodeExecutionResult(genai.OutcomeOK, "42"))},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("The answer is 42"))},
			},
			processed: []*a2a.TaskArtifactUpdateEvent{
				newNonPartialArtifactEvent(task, func() *a2a.Part {
					p := a2a.NewDataPart(map[string]any{"code": "get_the_answer()", "language": string(genai.LanguagePython)})
					p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeCodeExecutableCode)
					return p
				}()),
				newNonPartialArtifactUpdateEvent(task, func() *a2a.Part {
					p := a2a.NewDataPart(map[string]any{"outcome": string(genai.OutcomeOK), "output": "42"})
					p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeCodeExecResult)
					return p
				}()),
				newNonPartialArtifactUpdateEvent(task, a2a.NewTextPart("The answer is 42")),
			},
			terminal: []a2a.Event{newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil)},
		},
		{
			name: "failed without artifacts",
			events: []*session.Event{
				{LLMResponse: model.LLMResponse{ErrorCode: "1", ErrorMessage: "failed"}},
			},
			terminal: []a2a.Event{
				toTaskFailedUpdateEvent(
					task, errorFromResponse(&model.LLMResponse{ErrorCode: "1", ErrorMessage: "failed"}),
					map[string]any{ToA2AMetaKey("error_code"): "1"},
					true,
				),
			},
		},
		{
			name: "the first failure is returned",
			events: []*session.Event{
				{LLMResponse: model.LLMResponse{ErrorCode: "1", ErrorMessage: "failed 1"}},
				{LLMResponse: model.LLMResponse{ErrorCode: "2", ErrorMessage: "failed 2"}},
			},
			terminal: []a2a.Event{
				toTaskFailedUpdateEvent(
					task, errorFromResponse(&model.LLMResponse{ErrorCode: "1", ErrorMessage: "failed 1"}),
					map[string]any{ToA2AMetaKey("error_code"): "1"},
					true,
				),
			},
		},
		{
			name: "failed with artifacts",
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("The answer is"))},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("42"))},
				{LLMResponse: model.LLMResponse{ErrorCode: "1", ErrorMessage: "failed"}},
			},
			processed: []*a2a.TaskArtifactUpdateEvent{
				newNonPartialArtifactEvent(task, a2a.NewTextPart("The answer is")),
				newNonPartialArtifactUpdateEvent(task, a2a.NewTextPart("42")),
			},
			terminal: []a2a.Event{
				toTaskFailedUpdateEvent(
					task, errorFromResponse(&model.LLMResponse{ErrorCode: "1", ErrorMessage: "failed"}),
					map[string]any{ToA2AMetaKey("error_code"): "1"},
					true,
				),
			},
		},
		{
			name: "failed before receiving all parts",
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("The answer is"))},
				{LLMResponse: model.LLMResponse{ErrorCode: "1", ErrorMessage: "failed"}},
				{LLMResponse: modelResponseFromParts(genai.NewPartFromText("42"))},
			},
			processed: []*a2a.TaskArtifactUpdateEvent{
				newNonPartialArtifactEvent(task, a2a.NewTextPart("The answer is")),
				newNonPartialArtifactUpdateEvent(task, a2a.NewTextPart("42")),
			},
			terminal: []a2a.Event{
				toTaskFailedUpdateEvent(
					task, errorFromResponse(&model.LLMResponse{ErrorCode: "1", ErrorMessage: "failed"}),
					map[string]any{ToA2AMetaKey("error_code"): "1"},
					true,
				),
			},
		},
		{
			name: "input_required not produced for a normal function call",
			events: []*session.Event{
				{LLMResponse: modelResponseFromParts(genai.NewPartFromFunctionCall("get_weather", map[string]any{"city": "Warsaw"}))},
			},
			processed: []*a2a.TaskArtifactUpdateEvent{
				newNonPartialArtifactEvent(task, func() *a2a.Part {
					p := a2a.NewDataPart(map[string]any{"name": "get_weather", "args": map[string]any{"city": "Warsaw"}})
					p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionCall)
					p.SetMeta(a2aDataPartMetaLongRunningKey, false)
					return p
				}()),
			},
			terminal: []a2a.Event{
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil),
			},
		},
		{
			name: "input_required produced for long running function",
			events: []*session.Event{
				{
					LongRunningToolIDs: []string{"get_weather"},
					LLMResponse: modelResponseFromParts(&genai.Part{
						FunctionCall: &genai.FunctionCall{ID: "get_weather", Name: "weather", Args: map[string]any{"city": "Warsaw"}},
					}),
				},
			},
			processed: nil,
			terminal: []a2a.Event{
				newFinalStatusUpdate(task, a2a.TaskStateInputRequired, &a2a.Message{
					Role: a2a.MessageRoleAgent,
					Parts: []*a2a.Part{
						func() *a2a.Part {
							p := a2a.NewDataPart(map[string]any{"id": "get_weather", "name": "weather", "args": map[string]any{"city": "Warsaw"}})
							p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionCall)
							p.SetMeta(a2aDataPartMetaLongRunningKey, true)
							return p
						}(),
					},
				}),
			},
		},
		{
			name: "long running tool call before receiving all parts",
			events: []*session.Event{
				{
					LongRunningToolIDs: []string{"get_weather"},
					LLMResponse: modelResponseFromParts(&genai.Part{
						FunctionCall: &genai.FunctionCall{ID: "get_weather", Name: "weather", Args: map[string]any{"city": "Warsaw"}},
					}),
				},
				{
					LLMResponse: modelResponseFromParts(genai.NewPartFromText("This will take a while")),
				},
			},
			processed: []*a2a.TaskArtifactUpdateEvent{
				newNonPartialArtifactEvent(task, a2a.NewTextPart("This will take a while")),
			},

			terminal: []a2a.Event{
				newFinalStatusUpdate(task, a2a.TaskStateInputRequired, &a2a.Message{
					Role: a2a.MessageRoleAgent,
					Parts: []*a2a.Part{
						func() *a2a.Part {
							p := a2a.NewDataPart(map[string]any{"id": "get_weather", "name": "weather", "args": map[string]any{"city": "Warsaw"}})
							p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionCall)
							p.SetMeta(a2aDataPartMetaLongRunningKey, true)
							return p
						}(),
					},
				}),
			},
		},
		{
			name: "long running tool response without ID",
			events: []*session.Event{
				{
					LongRunningToolIDs: []string{"get_weather"},
					LLMResponse: modelResponseFromParts(&genai.Part{
						FunctionCall: &genai.FunctionCall{ID: "get_weather", Name: "weather", Args: map[string]any{"city": "Warsaw"}},
					}),
				},
				{
					// No LongRunningToolIDs here
					LLMResponse: modelResponseFromParts(&genai.Part{
						FunctionResponse: &genai.FunctionResponse{ID: "get_weather", Name: "weather", Response: map[string]any{"status": "pending"}},
					}),
				},
			},
			processed: nil,
			terminal: []a2a.Event{
				newFinalStatusUpdate(task, a2a.TaskStateInputRequired, &a2a.Message{
					Role: a2a.MessageRoleAgent,
					Parts: []*a2a.Part{
						func() *a2a.Part {
							p := a2a.NewDataPart(map[string]any{"id": "get_weather", "name": "weather", "args": map[string]any{"city": "Warsaw"}})
							p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionCall)
							p.SetMeta(a2aDataPartMetaLongRunningKey, true)
							return p
						}(),
						func() *a2a.Part {
							p := a2a.NewDataPart(map[string]any{"id": "get_weather", "name": "weather", "response": map[string]any{"status": "pending"}})
							p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionResponse)
							return p
						}(),
					},
				}),
			},
		},
		{
			name: "actions in completed event meta",
			events: []*session.Event{
				{ID: "125", InvocationID: "345", Actions: session.EventActions{Escalate: true, TransferToAgent: "a-2"}},
			},
			terminal: []a2a.Event{
				&a2a.TaskStatusUpdateEvent{
					TaskID:    task.ID,
					ContextID: task.ContextID,
					Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
					Metadata:  map[string]any{metadataEscalateKey: true, metadataTransferToAgentKey: "a-2"},
				},
			},
		},
		{
			name: "last agent transfer is returned",
			events: []*session.Event{
				{ID: "125", InvocationID: "345", Actions: session.EventActions{TransferToAgent: "a-2"}},
				{ID: "126", InvocationID: "346", Actions: session.EventActions{TransferToAgent: "a-3"}},
			},
			terminal: []a2a.Event{
				&a2a.TaskStatusUpdateEvent{
					TaskID:    task.ID,
					ContextID: task.ContextID,
					Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
					Metadata:  map[string]any{metadataTransferToAgentKey: "a-3"},
				},
			},
		},
		{
			name: "actions not overwritten by subsequent events",
			events: []*session.Event{
				{
					LLMResponse: modelResponseFromParts(genai.NewPartFromText("The answer is")),
					Actions:     session.EventActions{Escalate: true, TransferToAgent: "a-2"},
				},
				{LLMResponse: model.LLMResponse{ErrorCode: "1", ErrorMessage: "failed"}},
			},
			processed: []*a2a.TaskArtifactUpdateEvent{
				newNonPartialArtifactEvent(task, a2a.NewTextPart("The answer is")),
			},
			terminal: []a2a.Event{
				toTaskFailedUpdateEvent(
					task, errorFromResponse(&model.LLMResponse{ErrorCode: "1", ErrorMessage: "failed"}),
					map[string]any{ToA2AMetaKey("error_code"): "1", metadataEscalateKey: true, metadataTransferToAgentKey: "a-2"},
					true,
				),
			},
		},
		{
			name: "partial events parts marked",
			events: []*session.Event{
				{
					LLMResponse: modelPartialResponseFromParts(
						genai.NewPartFromText("The answer is"),
						genai.NewPartFromExecutableCode("get_the_answer()", genai.LanguagePython)),
				},
				{LLMResponse: modelPartialResponseFromParts(
					genai.NewPartFromCodeExecutionResult(genai.OutcomeOK, "42"),
					genai.NewPartFromText("42"),
				)},
			},
			processed: []*a2a.TaskArtifactUpdateEvent{
				newLegacyPartialArtifactUpdate(task, artifactIDPlaceholder, []*a2a.Part{
					func() *a2a.Part {
						p := a2a.NewTextPart("The answer is")
						p.SetMeta(ToA2AMetaKey("partial"), true)
						return p
					}(),
					func() *a2a.Part {
						p := a2a.NewDataPart(map[string]any{"code": "get_the_answer()", "language": string(genai.LanguagePython)})
						p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeCodeExecutableCode)
						p.SetMeta(ToA2AMetaKey("partial"), true)
						return p
					}(),
				}),
				newLegacyPartialArtifactUpdate(task, artifactIDPlaceholder, []*a2a.Part{
					func() *a2a.Part {
						p := a2a.NewDataPart(map[string]any{"outcome": string(genai.OutcomeOK), "output": "42"})
						p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeCodeExecResult)
						p.SetMeta(ToA2AMetaKey("partial"), true)
						return p
					}(),
					func() *a2a.Part {
						p := a2a.NewTextPart("42")
						p.SetMeta(ToA2AMetaKey("partial"), true)
						return p
					}(),
				}),
			},
			terminal: []a2a.Event{
				newDiscardPartialArtifactUpdate(task),
				newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil),
			},
		},
		{
			name: "metadata merging",
			events: []*session.Event{{
				InvocationID: "test-invocation-id",
				LLMResponse:  modelResponseFromParts(genai.NewPartFromText("Hello")),
			}},
			processed: []*a2a.TaskArtifactUpdateEvent{
				func() *a2a.TaskArtifactUpdateEvent {
					ev := newNonPartialArtifactEvent(task, a2a.NewTextPart("Hello"))
					ev.Metadata[ToA2AMetaKey("invocation_id")] = "test-invocation-id"
					return ev
				}(),
			},
			terminal: []a2a.Event{newFinalStatusUpdate(task, a2a.TaskStateCompleted, nil)},
		},
	}

	for _, tc := range testCases {
		ignoreFields := []cmp.Option{
			cmpopts.IgnoreFields(a2a.Message{}, "ID"),
			cmpopts.IgnoreFields(a2a.Artifact{}, "ID"),
			cmpopts.IgnoreFields(a2a.TaskStatus{}, "Timestamp"),
		}
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID}
			processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), false)

			var gotEvents []*a2a.TaskArtifactUpdateEvent
			for _, event := range tc.events {
				got, err := processor.process(t.Context(), event)
				if err != nil {
					t.Fatalf("processor.process() error = %v, want nil", err)
				}
				if got != nil {
					gotEvents = append(gotEvents, got)
				}
			}

			if diff := cmp.Diff(tc.processed, gotEvents, ignoreFields...); diff != "" {
				t.Fatalf("processor.process() wrong result (+got,-want)\ngot = %v\nwant = %v\ndiff = %s", gotEvents, tc.events, diff)
			}

			gotTerminal := makeTerminalEvents(processor)
			if diff := cmp.Diff(tc.terminal, gotTerminal, ignoreFields...); diff != "" {
				t.Fatalf("processor.makeTerminalEvents() wrong result (+got,-want)\ngot = %v\nwant = %v\ndiff = %s", gotTerminal, tc.terminal, diff)
			}
		})
	}
}

func TestEventProcessor_ArtifactUpdates(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}

	events := []*session.Event{
		{
			LLMResponse: modelResponseFromParts(genai.NewPartFromExecutableCode("find_cat()", genai.LanguagePython)),
		},
		{
			LLMResponse: modelResponseFromParts(
				genai.NewPartFromCodeExecutionResult(genai.OutcomeOK, "https://cats.com/image.png"),
				genai.NewPartFromText("A cat image was downloaded to /home/me/cat.png"),
				genai.NewPartFromFunctionCall("download", map[string]any{"from": "https://cats.com/image.png", "to": "/home/me/cat.png"}),
			),
		},
		{
			LLMResponse: modelResponseFromParts(genai.NewPartFromFunctionResponse("download", map[string]any{"status": "ok"})),
		},
		{
			LLMResponse: modelResponseFromParts(genai.NewPartFromText("A cat image was downloaded to /home/me/cat.png")),
		},
	}

	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID}
	processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), false)
	got := make([]*a2a.TaskArtifactUpdateEvent, len(events))
	for i, event := range events {
		processed, err := processor.process(t.Context(), event)
		if err != nil {
			t.Fatalf("processor.process() error for %d-th = %v, want nil", i, err)
		}
		got[i] = processed
	}

	if len(events) != len(got) {
		t.Fatalf("processor.process() returned %d events, want %d\nevents = %v", len(got), len(events), got)
	}
	if got[0].Append || got[0].LastChunk {
		t.Fatalf("processor.process()[0] = %+v, want {Append=false, LastChunk=false}", got[0])
	}
	wantID := got[0].Artifact.ID
	for i := range len(got) - 1 {
		event := got[i+1]
		if event.LastChunk {
			t.Fatalf("processor.process()[%d] = %+v, want LastChunk=false", i, event)
		}
		if event.Artifact.ID != wantID {
			t.Fatalf("processor.process()[%d] ID = %v, got %v", i, event.Artifact.ID, wantID)
		}
	}

	terminal := makeTerminalEvents(processor)
	if len(terminal) != 1 {
		t.Fatalf("processor.makeTerminalEvents() = %v, want [finalStatusUpdate]", terminal)
	}
}

func TestEventProcessor_PartialEventsAreDiscardedAsAnArtifact(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}

	events := []*session.Event{
		{LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText("Hello, "))},
		{LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText("world!"))},
		{LLMResponse: modelResponseFromParts(genai.NewPartFromText("Hello, world!"))},
	}

	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID}
	processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), false)
	got := make([]*a2a.TaskArtifactUpdateEvent, len(events))
	for i, event := range events {
		processed, err := processor.process(t.Context(), event)
		if err != nil {
			t.Fatalf("processor.process() error for %d-th = %v, want nil", i, err)
		}
		got[i] = processed
	}

	if len(events) != len(got) {
		t.Fatalf("processor.process() returned %d events, want %d\nevents = %v", len(got), len(events), got)
	}

	lastI := len(events) - 1
	if got[0].Append || got[0].LastChunk {
		t.Fatalf("processor.process()[0] = %+v, want {Append=false, LastChunk=false}", got[0])
	}
	if got[lastI].Append || got[lastI].LastChunk {
		t.Fatalf("processor.process()[lastI] = %+v, want {Append=false, LastChunk=false}", got[lastI])
	}

	if got[0].Artifact.ID != got[1].Artifact.ID {
		t.Fatal("processor.process() partial events applied to different artifact")
	}
	if got[0].Artifact.ID == got[lastI].Artifact.ID {
		t.Fatal("processor.process() final event applied to partial artifact")
	}

	for i, event := range got {
		if event.LastChunk {
			t.Fatalf("processor.process()[%d] = %+v, want LastChunk=false", i, event)
		}
	}

	terminal := makeTerminalEvents(processor)
	finalUpdate, ok := terminal[0].(*a2a.TaskArtifactUpdateEvent)
	if len(terminal) != 2 || !ok {
		t.Fatalf("processor.makeTerminalEvents() = %v, want [finalArtifactChunk, finalStatusUpdate]", terminal)
	}
	wantEvent := &a2a.TaskArtifactUpdateEvent{
		TaskID:    task.ID,
		ContextID: task.ContextID,
		Artifact: &a2a.Artifact{
			ID: got[0].Artifact.ID,
			Parts: a2a.ContentParts{func() *a2a.Part {
				p := a2a.NewDataPart(map[string]any{})
				p.SetMeta(metadataPartialKey, true)
				return p
			}()},
			Metadata: map[string]any{metadataPartialKey: true},
		},
		Metadata:  map[string]any{metadataPartialKey: true},
		Append:    false,
		LastChunk: true,
	}
	if diff := cmp.Diff(wantEvent, finalUpdate); diff != "" {
		t.Fatalf("makeTerminalEvents() wrong result (+got,-want) diff = %s", diff)
	}
}

func makeTerminalEvents(processor *eventProcessor) []a2a.Event {
	result := make([]a2a.Event, 0, 2)
	if finalUpdate := processor.eventToArtifact.makeFinalUpdate(); finalUpdate != nil {
		result = append(result, finalUpdate)
	}
	result = append(result, processor.makeFinalStatusUpdate())
	return result
}

type recordedWarn struct {
	message string
	errText string
}

type warnLogRecorder struct {
	mu      sync.Mutex
	records []recordedWarn
}

func (r *warnLogRecorder) Enabled(context.Context, slog.Level) bool { return true }

func (r *warnLogRecorder) Handle(_ context.Context, rec slog.Record) error {
	if rec.Level != slog.LevelWarn {
		return nil
	}
	var errText string
	rec.Attrs(func(attr slog.Attr) bool {
		if attr.Key == "error" {
			errText = attr.Value.String()
			return false
		}
		return true
	})
	r.mu.Lock()
	defer r.mu.Unlock()
	r.records = append(r.records, recordedWarn{message: rec.Message, errText: errText})
	return nil
}

func (r *warnLogRecorder) WithAttrs([]slog.Attr) slog.Handler { return r }
func (r *warnLogRecorder) WithGroup(string) slog.Handler      { return r }

func (r *warnLogRecorder) agentRunFailedWarns() []recordedWarn {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []recordedWarn
	for _, rec := range r.records {
		if rec.message == "agent run failed" {
			out = append(out, rec)
		}
	}
	return out
}

func TestEventProcessor_MakeTaskFailedEvent(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID}
	cause := errors.New("internal db connection refused")

	t.Run("redacted by default logs warning", func(t *testing.T) {
		warns := &warnLogRecorder{}
		ctx := log.AttachLogger(t.Context(), slog.New(warns))
		processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), false)
		event := processor.makeTaskFailedEvent(ctx, cause, nil)
		if got := event.Status.Message.Parts[0].Text(); got != "agent run failed" {
			t.Fatalf("task status message = %q, want %q", got, "agent run failed")
		}
		gotWarns := warns.agentRunFailedWarns()
		if len(gotWarns) != 1 {
			t.Fatalf("got %d warn logs, want 1", len(gotWarns))
		}
		if gotWarns[0].errText != cause.Error() {
			t.Fatalf("logged error = %q, want %q", gotWarns[0].errText, cause.Error())
		}
	})

	t.Run("exposed when configured skips warning", func(t *testing.T) {
		warns := &warnLogRecorder{}
		ctx := log.AttachLogger(t.Context(), slog.New(warns))
		processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), true)
		event := processor.makeTaskFailedEvent(ctx, cause, nil)
		if got := event.Status.Message.Parts[0].Text(); got != cause.Error() {
			t.Fatalf("task status message = %q, want %q", got, cause.Error())
		}
		if gotWarns := warns.agentRunFailedWarns(); len(gotWarns) != 0 {
			t.Fatalf("got %d warn logs, want 0", len(gotWarns))
		}
	})

	t.Run("redacted remote event strips a2a:response metadata", func(t *testing.T) {
		failedResp := map[string]any{
			"status": map[string]any{
				"state":   "TASK_STATE_FAILED",
				"message": map[string]any{"parts": []any{map[string]any{"text": "secret"}}},
			},
		}

		t.Run("preserves sibling custom metadata keys", func(t *testing.T) {
			processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), false)
			ev := &session.Event{
				LLMResponse: model.LLMResponse{
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:   "remote-1",
						customMetaResponseKey: failedResp,
						"user_key":            "keep",
					},
				},
			}
			failed := processor.makeTaskFailedEvent(t.Context(), cause, ev)
			cm, ok := failed.Metadata[metadataCustomMetaKey].(map[string]any)
			if !ok {
				t.Fatalf("metadata[%q] = %T, want map[string]any", metadataCustomMetaKey, failed.Metadata[metadataCustomMetaKey])
			}
			if _, hasResp := cm[customMetaResponseKey]; hasResp {
				t.Fatalf("metadata[%q] still contains %q: %v", metadataCustomMetaKey, customMetaResponseKey, cm)
			}
			if cm["user_key"] != "keep" || cm[customMetaTaskIDKey] != "remote-1" {
				t.Fatalf("sibling custom metadata lost: %v", cm)
			}
			if _, stillOnInput := ev.CustomMetadata[customMetaResponseKey]; !stillOnInput {
				t.Fatalf("input event.CustomMetadata was mutated")
			}
		})

		t.Run("deletes empty custom metadata container", func(t *testing.T) {
			processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), false)
			ev := &session.Event{
				LLMResponse: model.LLMResponse{
					CustomMetadata: map[string]any{
						customMetaResponseKey: failedResp,
					},
				},
			}
			failed := processor.makeTaskFailedEvent(t.Context(), cause, ev)
			if _, exists := failed.Metadata[metadataCustomMetaKey]; exists {
				t.Fatalf("empty %q container was not deleted: %v", metadataCustomMetaKey, failed.Metadata[metadataCustomMetaKey])
			}
		})

		t.Run("exposed remote event preserves a2a:response metadata", func(t *testing.T) {
			processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), true)
			ev := &session.Event{
				LLMResponse: model.LLMResponse{
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:   "remote-1",
						customMetaResponseKey: failedResp,
					},
				},
			}
			failed := processor.makeTaskFailedEvent(t.Context(), cause, ev)
			cm, ok := failed.Metadata[metadataCustomMetaKey].(map[string]any)
			if !ok {
				t.Fatalf("metadata[%q] = %T, want map[string]any", metadataCustomMetaKey, failed.Metadata[metadataCustomMetaKey])
			}
			if _, hasResp := cm[customMetaResponseKey]; !hasResp {
				t.Fatalf("metadata[%q] missing %q when ExposeErrorDetails is true: %v", metadataCustomMetaKey, customMetaResponseKey, cm)
			}
		})
	})
}

func TestEventProcessor_RemoteAgentErrorRedaction(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID}
	realisticFailedResp := map[string]any{
		"status": map[string]any{
			"state":   "TASK_STATE_FAILED",
			"message": map[string]any{"parts": []any{map[string]any{"text": "internal db connection refused"}}},
		},
	}

	testCases := []struct {
		name                   string
		event                  *session.Event
		exposeErrorDetails     bool
		wantArtifact           bool
		wantStatusText         string
		wantExtraDataPart      map[string]any
		wantResponseMetaKept   bool
		wantCustomMetaOmitted  bool
		wantKeptCustomMetaKeys []string
		wantWarnCount          int
		wantWarnContain        string
		wantCauseContain       string
	}{
		{
			name: "ADK remote peer failure redacted by default",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					ErrorMessage: "agent run failed: internal db connection refused",
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:   "remote-task-1",
						customMetaResponseKey: realisticFailedResp,
					},
				},
			},
			wantStatusText:         "agent run failed",
			wantKeptCustomMetaKeys: []string{customMetaTaskIDKey},
			wantWarnCount:          1,
			wantWarnContain:        "internal db connection refused",
			wantCauseContain:       "internal db connection refused",
		},
		{
			name: "non-ADK multi-part and duplicate failure drops all text parts",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{
						genai.NewPartFromText("query failed"),
						genai.NewPartFromText("query failed"),
						genai.NewPartFromText("postgres://user:pass@10.0.0.5:5432/db stack trace"),
					}, genai.RoleModel),
					ErrorMessage: "query failed",
					CustomMetadata: map[string]any{
						customMetaContextIDKey: "remote-ctx-1",
					},
				},
			},
			wantStatusText:         "agent run failed",
			wantKeptCustomMetaKeys: []string{customMetaContextIDKey},
			wantWarnCount:          1,
			wantWarnContain:        "query failed",
			wantCauseContain:       "query failed",
		},
		{
			name: "remote peer failure via response metadata redacted while keeping extra DataPart",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{
						genai.NewPartFromText("agent run failed: upstream unauthorized"),
						{InlineData: &genai.Blob{
							Data:     []byte(`<a2a_datapart_json>{"error_type":"auth_required"}</a2a_datapart_json>`),
							MIMEType: "text/plain",
						}},
					}, genai.RoleModel),
					ErrorMessage:   "agent run failed: upstream unauthorized",
					CustomMetadata: map[string]any{customMetaResponseKey: realisticFailedResp},
				},
			},
			wantStatusText:        "agent run failed",
			wantExtraDataPart:     map[string]any{"error_type": "auth_required"},
			wantCustomMetaOmitted: true,
			wantWarnCount:         1,
			wantWarnContain:       "upstream unauthorized",
			wantCauseContain:      "upstream unauthorized",
		},
		{
			name: "remote peer failure exposed when configured",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					ErrorMessage: "agent run failed: internal db connection refused",
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:   "remote-task-1",
						customMetaResponseKey: realisticFailedResp,
					},
				},
			},
			exposeErrorDetails:   true,
			wantStatusText:       `llm error response: "agent run failed: internal db connection refused"`,
			wantResponseMetaKept: true,
			wantWarnCount:        0,
			wantCauseContain:     "internal db connection refused",
		},
		{
			name: "model backend LLM error stays relayed even when redacted",
			event: &session.Event{
				LLMResponse: model.LLMResponse{
					ErrorCode:    "503",
					ErrorMessage: "model overloaded",
				},
			},
			wantStatusText:        `llm error response (code 503): "model overloaded"`,
			wantCustomMetaOmitted: true,
			wantWarnCount:         0,
			wantCauseContain:      "model overloaded",
		},
	}

	assertResponseMeta := func(t *testing.T, meta map[string]any, wantKept, wantOmitted bool, wantSiblingKeys ...string) {
		t.Helper()
		cm, hasContainer := meta[metadataCustomMetaKey].(map[string]any)
		if wantOmitted {
			if hasContainer {
				t.Fatalf("metadata[%q] = %v, want omitted", metadataCustomMetaKey, cm)
			}
			return
		}
		if wantKept {
			if !hasContainer {
				t.Fatalf("metadata[%q] missing, want present with %q", metadataCustomMetaKey, customMetaResponseKey)
			}
			if _, hasResp := cm[customMetaResponseKey]; !hasResp {
				t.Fatalf("metadata[%q] missing %q: %v", metadataCustomMetaKey, customMetaResponseKey, cm)
			}
			return
		}
		if hasContainer {
			if _, hasResp := cm[customMetaResponseKey]; hasResp {
				t.Fatalf("metadata[%q] still contains %q: %v", metadataCustomMetaKey, customMetaResponseKey, cm)
			}
		}
		for _, key := range wantSiblingKeys {
			if !hasContainer {
				t.Fatalf("metadata[%q] missing, want preserved sibling key %q", metadataCustomMetaKey, key)
			}
			if _, ok := cm[key]; !ok {
				t.Fatalf("metadata[%q] lost sibling key %q: %v", metadataCustomMetaKey, key, cm)
			}
		}
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			warns := &warnLogRecorder{}
			ctx := log.AttachLogger(t.Context(), slog.New(warns))
			processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), tc.exposeErrorDetails)

			artifact, err := processor.process(ctx, tc.event)
			if err != nil {
				t.Fatalf("processor.process() error = %v, want nil", err)
			}
			if (artifact != nil) != tc.wantArtifact {
				t.Fatalf("processor.process() artifact = %v, wantArtifact=%v", artifact, tc.wantArtifact)
			}
			if processor.failedCause == nil || !strings.Contains(processor.failedCause.Error(), tc.wantCauseContain) {
				t.Fatalf("failedCause = %v, want containing %q", processor.failedCause, tc.wantCauseContain)
			}

			finalStatus := processor.makeFinalStatusUpdate()
			if finalStatus == nil || finalStatus.Status.State != a2a.TaskStateFailed {
				t.Fatalf("finalStatus = %v, want TaskStateFailed", finalStatus)
			}
			gotParts := finalStatus.Status.Message.Parts
			wantLen := 1
			if tc.wantExtraDataPart != nil {
				wantLen = 2
			}
			if len(gotParts) != wantLen {
				t.Fatalf("len(Parts) = %d, want %d (%v)", len(gotParts), wantLen, gotParts)
			}
			if gotParts[0].Text() != tc.wantStatusText {
				t.Fatalf("Parts[0].Text() = %q, want %q", gotParts[0].Text(), tc.wantStatusText)
			}
			if tc.wantExtraDataPart != nil {
				if diff := cmp.Diff(tc.wantExtraDataPart, gotParts[1].Data()); diff != "" {
					t.Fatalf("Parts[1].Data() mismatch (-want,+got):\n%s", diff)
				}
			}

			assertResponseMeta(t, finalStatus.Metadata, tc.wantResponseMetaKept, tc.wantCustomMetaOmitted, tc.wantKeptCustomMetaKeys...)

			gotWarns := warns.agentRunFailedWarns()
			if len(gotWarns) != tc.wantWarnCount {
				t.Fatalf("got %d warn logs, want %d", len(gotWarns), tc.wantWarnCount)
			}
			if tc.wantWarnCount > 0 && !strings.Contains(gotWarns[0].errText, tc.wantWarnContain) {
				t.Fatalf("logged error = %q, want containing %q", gotWarns[0].errText, tc.wantWarnContain)
			}
		})
	}

	t.Run("ErrorCode-only remote artifact event preserves text and strips response metadata", func(t *testing.T) {
		warns := &warnLogRecorder{}
		ctx := log.AttachLogger(t.Context(), slog.New(warns))
		processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), false)

		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content:   genai.NewContentFromText("partial answer before limit", genai.RoleModel),
				ErrorCode: "MAX_TOKENS",
				CustomMetadata: map[string]any{
					customMetaTaskIDKey:   "remote-task-1",
					customMetaResponseKey: map[string]any{"status": map[string]any{"state": "TASK_STATE_WORKING"}},
				},
			},
		}
		artifact, err := processor.process(ctx, ev)
		if err != nil {
			t.Fatalf("processor.process() error = %v", err)
		}
		if artifact == nil || len(artifact.Artifact.Parts) != 1 || artifact.Artifact.Parts[0].Text() != "partial answer before limit" {
			t.Fatalf("artifact = %v, want 1 text part preserving peer answer", artifact)
		}
		assertResponseMeta(t, artifact.Metadata, false, false, customMetaTaskIDKey)
	})

	t.Run("second non-ADK remote peer failure still strips raw error from artifact", func(t *testing.T) {
		warns := &warnLogRecorder{}
		ctx := log.AttachLogger(t.Context(), slog.New(warns))
		processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), false)

		first := &session.Event{
			LLMResponse: model.LLMResponse{
				ErrorMessage:   "agent run failed: first failure",
				CustomMetadata: map[string]any{customMetaTaskIDKey: "remote-task-1"},
			},
		}
		second := &session.Event{
			LLMResponse: model.LLMResponse{
				Content:        genai.NewContentFromText("postgres://secret-second-failure", genai.RoleModel),
				ErrorMessage:   "postgres://secret-second-failure",
				CustomMetadata: map[string]any{customMetaTaskIDKey: "remote-task-2"},
			},
		}
		if _, err := processor.process(ctx, first); err != nil {
			t.Fatalf("first processor.process() error = %v", err)
		}
		artifact, err := processor.process(ctx, second)
		if err != nil {
			t.Fatalf("second processor.process() error = %v", err)
		}
		if artifact != nil {
			t.Fatalf("second processor.process() artifact = %v, want nil (raw error text must be stripped)", artifact)
		}
		finalStatus := processor.makeFinalStatusUpdate()
		if len(finalStatus.Status.Message.Parts) != 1 || finalStatus.Status.Message.Parts[0].Text() != "agent run failed" {
			t.Fatalf("finalStatus parts = %v, want single redacted part", finalStatus.Status.Message.Parts)
		}
	})

	t.Run("model backend LLM error with content still emits artifact", func(t *testing.T) {
		processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), false)
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content:      genai.NewContentFromText("partial model output", genai.RoleModel),
				ErrorMessage: "model overloaded",
			},
		}
		artifact, err := processor.process(t.Context(), ev)
		if err != nil {
			t.Fatalf("processor.process() error = %v", err)
		}
		if artifact == nil || len(artifact.Artifact.Parts) != 1 || artifact.Artifact.Parts[0].Text() != "partial model output" {
			t.Fatalf("artifact = %v, want model output artifact", artifact)
		}
		finalStatus := processor.makeFinalStatusUpdate()
		if len(finalStatus.Status.Message.Parts) != 2 || finalStatus.Status.Message.Parts[0].Text() != `llm error response: "model overloaded"` {
			t.Fatalf("finalStatus parts = %v, want relayed model error + partial content", finalStatus.Status.Message.Parts)
		}
	})
}

// TestEventProcessor_PartialLongRunningCallsAreNotRequired covers a streamed
// call whose preview carries an ID the complete event does not repeat, as
// happens when Gemini streams function call arguments.
func TestEventProcessor_PartialLongRunningCallsAreNotRequired(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	call := func(id string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: "approve"}}
	}
	preview := &session.Event{
		LLMResponse:        modelPartialResponseFromParts(genai.NewPartFromText("Asking."), call("preview")),
		LongRunningToolIDs: []string{"preview"},
	}
	complete := &session.Event{
		LLMResponse:        modelResponseFromParts(call("stored")),
		LongRunningToolIDs: []string{"stored"},
	}

	tests := []struct {
		name      string
		events    []*session.Event
		wantState a2a.TaskState
		wantIDs   []string
	}{
		{
			name:      "only the complete call is required",
			events:    []*session.Event{preview, complete},
			wantState: a2a.TaskStateInputRequired,
			wantIDs:   []string{"stored"},
		},
		{
			name:      "a preview alone requires no input",
			events:    []*session.Event{preview},
			wantState: a2a.TaskStateCompleted,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID}
			processor := newEventProcessor(reqCtx, invocationMeta{}, nil, newLegacyArtifactMaker(reqCtx), false)
			for i, event := range tc.events {
				got, err := processor.process(t.Context(), event)
				if err != nil {
					t.Fatalf("processor.process() error for %d-th = %v", i, err)
				}
				// The preview keeps its text and loses its call, as the
				// complete event loses the call the status carries.
				if i == 0 {
					if got == nil || len(got.Artifact.Parts) != 1 || got.Artifact.Parts[0].Text() != "Asking." {
						t.Errorf("processor.process() preview = %+v, want the text part alone", got)
					}
				} else if got != nil {
					t.Errorf("processor.process() complete = %+v, want nil", got)
				}
			}

			status := processor.makeFinalStatusUpdate()
			if status.Status.State != tc.wantState {
				t.Errorf("final state = %v, want %v", status.Status.State, tc.wantState)
			}
			var ids []string
			if status.Status.Message != nil {
				for _, part := range status.Status.Message.Parts {
					data, ok := part.Data().(map[string]any)
					if !ok {
						t.Fatalf("status part = %+v, want a data part", part)
					}
					id, _ := data["id"].(string)
					ids = append(ids, id)
				}
			}
			if diff := cmp.Diff(tc.wantIDs, ids); diff != "" {
				t.Errorf("required call IDs mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestGenAIPartConverterFilteredEvent(t *testing.T) {
	reqCtx := &a2asrv.ExecutorContext{TaskID: "task", ContextID: "ctx"}
	call := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "approval", Name: "approve"}}
	repeatedCall := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "approval", Name: "approve"}}
	text := genai.NewPartFromText("waiting")
	var seen []string
	converter := func(_ context.Context, event *session.Event, part *genai.Part) (*a2a.Part, error) {
		seen = append(seen, event.ID)
		want := call
		if event.ID == "mixed" {
			want = text
		}
		if part != want || event.Content == nil || len(event.Content.Parts) != 1 || event.Content.Parts[0] != want {
			t.Errorf("unexpected part or event content for %q", event.ID)
		}
		return a2a.NewTextPart("converted"), nil
	}
	processor := newEventProcessor(reqCtx, invocationMeta{}, converter, newLegacyArtifactMaker(reqCtx), false)
	// The call has already been collected when it reappears alongside text.
	first := &session.Event{ID: "first", LongRunningToolIDs: []string{"approval"}, LLMResponse: modelResponseFromParts(call)}
	mixed := &session.Event{ID: "mixed", LongRunningToolIDs: []string{"approval"}, LLMResponse: modelResponseFromParts(repeatedCall, text)}
	for _, event := range []*session.Event{first, mixed} {
		if _, err := processor.process(t.Context(), event); err != nil {
			t.Fatal(err)
		}
	}
	if diff := cmp.Diff([]string{"first", "mixed"}, seen); diff != "" {
		t.Errorf("converter event IDs (-want +got):\n%s", diff)
	}
	if len(mixed.Content.Parts) != 2 || mixed.Content.Parts[0] != repeatedCall || mixed.Content.Parts[1] != text {
		t.Error("processing changed the original mixed event")
	}
}
