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
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

func TestToSessionEvent(t *testing.T) {
	t.Parallel()
	taskID, contextID, branch, agentName := a2a.NewTaskID(), a2a.NewContextID(), "main", "a2a agent"
	a2aAgent, err := agent.New(agent.Config{Name: agentName})
	if err != nil {
		t.Fatalf("failed to create an agent: %v", err)
	}

	testCases := []struct {
		name                   string
		input                  a2a.Event
		want                   *session.Event
		longRunningFunctionIDs []string
	}{
		{
			name: "message",
			input: &a2a.Message{
				Parts:     a2a.ContentParts{a2a.NewTextPart("foo")},
				TaskID:    taskID,
				ContextID: contextID,
				Metadata: map[string]any{
					metadataGroundingKey:       map[string]any{"sourceFlaggingUris": []any{map[string]any{"sourceId": "id1"}}},
					metadataUsageKey:           map[string]any{"candidatesTokenCount": float64(12), "thoughtsTokenCount": float64(42)},
					metadataCustomMetaKey:      map[string]any{"nested": map[string]any{"key": "value"}},
					metadataTransferToAgentKey: "a-2",
					metadataEscalateKey:        true,
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content:           genai.NewContentFromParts([]*genai.Part{{Text: "foo"}}, genai.RoleModel),
					UsageMetadata:     &genai.GenerateContentResponseUsageMetadata{CandidatesTokenCount: 12, ThoughtsTokenCount: 42},
					GroundingMetadata: &genai.GroundingMetadata{SourceFlaggingUris: []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "id1"}}},
					CustomMetadata: map[string]any{
						"nested":               map[string]any{"key": "value"},
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					TurnComplete: true,
				},
				Author: agentName,
				Branch: branch,
				// TransferToAgent is peer-supplied metadata; this conversion
				// layer never restores it -- see
				// TestToSessionEventWithParts_TransferToAgentAlwaysRedacted and
				// TransferToAgentFromMeta, which a caller uses to restore it
				// explicitly after making its own trust decision about the peer.
				Actions: session.EventActions{Escalate: true},
			},
		},
		{
			name: "nil values",
			input: &a2a.Message{
				Parts:     a2a.ContentParts{a2a.NewTextPart("foo")},
				TaskID:    taskID,
				ContextID: contextID,
				Metadata: map[string]any{
					metadataGroundingKey:  nil,
					metadataUsageKey:      nil,
					metadataCustomMetaKey: nil,
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content:        genai.NewContentFromParts([]*genai.Part{{Text: "foo"}}, genai.RoleModel),
					CustomMetadata: map[string]any{customMetaTaskIDKey: string(taskID), customMetaContextIDKey: contextID},
					TurnComplete:   true,
				},
				Author: agentName,
				Branch: branch,
			},
		},
		{
			name: "message with no parts",
			input: &a2a.Message{
				TaskID:    taskID,
				ContextID: contextID,
				Parts:     a2a.ContentParts{},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					TurnComplete: true,
				},
				Author: agentName,
				Branch: branch,
			},
		},
		{
			name: "task",
			input: &a2a.Task{
				ID:        taskID,
				ContextID: contextID,
				Artifacts: []*a2a.Artifact{
					{ // long running key is ignored for non-input-required states
						ID: a2a.NewArtifactID(),
						Parts: a2a.ContentParts{
							func() *a2a.Part {
								p := a2a.NewDataPart(map[string]any{"id": "get_weather", "args": map[string]any{"city": "Warsaw"}, "name": "GetWeather"})
								p.Metadata = map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeFunctionCall, a2aDataPartMetaLongRunningKey: true}
								return p
							}(),
						},
					},
					{ID: a2a.NewArtifactID(), Parts: a2a.ContentParts{a2a.NewTextPart("foo")}},
					{ID: a2a.NewArtifactID(), Parts: a2a.ContentParts{a2a.NewTextPart("bar")}},
				},
				Status: a2a.TaskStatus{
					State:   a2a.TaskStateCompleted,
					Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("done")),
				},
				Metadata: map[string]any{
					metadataGroundingKey:  map[string]any{"sourceFlaggingUris": []any{map[string]any{"sourceId": "id1"}}},
					metadataUsageKey:      map[string]any{"candidatesTokenCount": float64(12), "thoughtsTokenCount": float64(42)},
					metadataCustomMetaKey: map[string]any{"nested": map[string]any{"key": "value"}},
					metadataEscalateKey:   true,
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								ID:   "get_weather",
								Args: map[string]any{"city": "Warsaw"},
								Name: "GetWeather",
							},
						},
						{Text: "foo"},
						{Text: "bar"},
						{Text: "done"},
					}, genai.RoleModel),
					UsageMetadata:     &genai.GenerateContentResponseUsageMetadata{CandidatesTokenCount: 12, ThoughtsTokenCount: 42},
					GroundingMetadata: &genai.GroundingMetadata{SourceFlaggingUris: []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "id1"}}},
					CustomMetadata: map[string]any{
						"nested":               map[string]any{"key": "value"},
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					TurnComplete: true,
				},
				Author:  agentName,
				Branch:  branch,
				Actions: session.EventActions{Escalate: true, SkipSummarization: true},
			},
		},
		{
			name: "terminal task with no parts",
			input: &a2a.Task{
				ID:        taskID,
				ContextID: contextID,
				Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					TurnComplete: true,
				},
				Author: agentName,
				Branch: branch,
			},
		},
		{
			name: "non-terminal task with no parts",
			input: &a2a.Task{
				ID:        taskID,
				ContextID: contextID,
				Status:    a2a.TaskStatus{State: a2a.TaskStateSubmitted},
			},
			want: nil,
		},
		{
			name: "task in input required",
			input: &a2a.Task{
				ID:        taskID,
				ContextID: contextID,
				Artifacts: []*a2a.Artifact{
					{
						ID: a2a.NewArtifactID(),
						Parts: a2a.ContentParts{
							func() *a2a.Part {
								p := a2a.NewDataPart(map[string]any{"id": "get_weather", "args": map[string]any{"city": "Warsaw"}, "name": "GetWeather"})
								p.Metadata = map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeFunctionCall, a2aDataPartMetaLongRunningKey: true}
								return p
							}(),
						},
					},
				},
				Status:   a2a.TaskStatus{State: a2a.TaskStateInputRequired},
				Metadata: map[string]any{metadataEscalateKey: true},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								ID:   "get_weather",
								Args: map[string]any{"city": "Warsaw"},
								Name: "GetWeather",
							},
						},
					}, genai.RoleModel),
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					TurnComplete: true,
				},
				LongRunningToolIDs: []string{"get_weather"},
				Author:             agentName,
				Branch:             branch,
				Actions:            session.EventActions{Escalate: true},
			},
		},
		{
			name: "artifact update",
			input: &a2a.TaskArtifactUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Artifact: &a2a.Artifact{
					ID: a2a.NewArtifactID(), Parts: a2a.ContentParts{a2a.NewTextPart("foo"), a2a.NewTextPart("bar")},
				},
				Metadata: map[string]any{
					metadataGroundingKey:  map[string]any{"sourceFlaggingUris": []any{map[string]any{"sourceId": "id1"}}},
					metadataUsageKey:      map[string]any{"candidatesTokenCount": float64(12), "thoughtsTokenCount": float64(42)},
					metadataCustomMetaKey: map[string]any{"nested": map[string]any{"key": "value"}},
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{
						{Text: "foo"},
						{Text: "bar"},
					}, genai.RoleModel),
					GroundingMetadata: &genai.GroundingMetadata{SourceFlaggingUris: []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "id1"}}},
					UsageMetadata:     &genai.GenerateContentResponseUsageMetadata{CandidatesTokenCount: 12, ThoughtsTokenCount: 42},
					CustomMetadata: map[string]any{
						"nested":               map[string]any{"key": "value"},
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					Partial: true,
				},
				Author: agentName,
				Branch: branch,
			},
		},
		{
			name: "artifact update with no parts is skipped",
			input: &a2a.TaskArtifactUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Artifact: &a2a.Artifact{
					ID:    a2a.NewArtifactID(),
					Parts: a2a.ContentParts{},
				},
			},
			want: nil,
		},
		{
			name: "artifact update with nil artifact is skipped",
			input: &a2a.TaskArtifactUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Artifact:  nil,
			},
			want: nil,
		},
		{
			name: "task with nil artifact skips nil entry",
			input: &a2a.Task{
				ID:        taskID,
				ContextID: contextID,
				Artifacts: []*a2a.Artifact{
					nil,
					{
						ID:    a2a.NewArtifactID(),
						Parts: a2a.ContentParts{a2a.NewTextPart("ok")},
					},
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("ok")}, genai.RoleModel),
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
				},
				Author: agentName,
				Branch: branch,
			},
		},
		{
			name: "artifact update restores actions from artifact metadata",
			input: &a2a.TaskArtifactUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Artifact: &a2a.Artifact{
					ID:       a2a.NewArtifactID(),
					Metadata: map[string]any{metadataEscalateKey: true},
					Parts:    a2a.ContentParts{a2a.NewTextPart("done")},
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("done")}, genai.RoleModel),
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					Partial: true,
				},
				Actions: session.EventActions{Escalate: true},
				Author:  agentName,
				Branch:  branch,
			},
		},
		{
			name: "artifact update with long running tool call",
			input: &a2a.TaskArtifactUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Artifact: &a2a.Artifact{
					ID: a2a.NewArtifactID(),
					Parts: a2a.ContentParts{
						func() *a2a.Part {
							p := a2a.NewDataPart(map[string]any{"id": "get_weather", "args": map[string]any{"city": "Warsaw"}, "name": "GetWeather"})
							p.Metadata = map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeFunctionCall, a2aDataPartMetaLongRunningKey: true}
							return p
						}(),
					},
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								ID:   "get_weather",
								Args: map[string]any{"city": "Warsaw"},
								Name: "GetWeather",
							},
						},
					}, genai.RoleModel),
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					Partial: true,
				},
				LongRunningToolIDs: []string{"get_weather"},
				Author:             agentName,
				Branch:             branch,
			},
		},
		{
			name: "final task status update with message",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State: a2a.TaskStateCompleted,
					Message: &a2a.Message{
						Parts: a2a.ContentParts{a2a.NewTextPart("foo")},
					},
				},
				Metadata: map[string]any{
					metadataGroundingKey:  map[string]any{"sourceFlaggingUris": []any{map[string]any{"sourceId": "id1"}}},
					metadataUsageKey:      map[string]any{"candidatesTokenCount": float64(12), "thoughtsTokenCount": float64(42)},
					metadataCustomMetaKey: map[string]any{"nested": map[string]any{"key": "value"}},
					metadataEscalateKey:   true,
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{{Text: "foo"}}, genai.RoleModel),
					CustomMetadata: map[string]any{
						"nested":               map[string]any{"key": "value"},
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					TurnComplete:      true,
					GroundingMetadata: &genai.GroundingMetadata{SourceFlaggingUris: []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "id1"}}},
					UsageMetadata:     &genai.GenerateContentResponseUsageMetadata{CandidatesTokenCount: 12, ThoughtsTokenCount: 42},
				},
				Actions: session.EventActions{Escalate: true},
				Author:  agentName,
				Branch:  branch,
			},
		},
		{
			name:  "final task status update without message",
			input: &a2a.TaskStatusUpdateEvent{TaskID: taskID, ContextID: contextID, Status: a2a.TaskStatus{State: a2a.TaskStateCompleted}},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					TurnComplete: true,
				},
				Author: agentName,
				Branch: branch,
			},
		},
		{
			name: "non final task status update message is a thought",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State: a2a.TaskStateWorking,
					Message: &a2a.Message{
						Parts: a2a.ContentParts{a2a.NewTextPart("foo")},
					},
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{{Text: "foo", Thought: true}}, genai.RoleModel),
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					Partial: true,
				},
				Author: agentName,
				Branch: branch,
			},
		},
		{
			name:  "non-final task status update without message is skipped",
			input: &a2a.TaskStatusUpdateEvent{TaskID: taskID, ContextID: contextID},
			want:  nil,
		},
		{
			name: "non-final task status update with an empty message is skipped",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State:   a2a.TaskStateWorking,
					Message: a2a.NewMessage(a2a.MessageRoleAgent),
				},
			},
			want: nil,
		},
		{
			name: "task status failed with single-part message",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State:   a2a.TaskStateFailed,
					Message: &a2a.Message{Parts: a2a.ContentParts{a2a.NewTextPart("failed with an error")}},
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content:      genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("failed with an error")}, genai.RoleModel),
					ErrorMessage: "failed with an error",
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					TurnComplete: true,
				},
				Author: agentName,
				Branch: branch,
			},
		},
		{
			name: "task with multiple artifacts and mixed long-running tools",
			input: &a2a.Task{
				ID:        taskID,
				ContextID: contextID,
				Artifacts: []*a2a.Artifact{
					{
						ID: "artifact-1",
						Parts: []*a2a.Part{
							a2a.NewTextPart("Checking weather..."),
							{
								Content: a2a.Data{Value: map[string]any{"id": "tool_1", "name": "GetWeather", "args": map[string]any{"city": "London"}}},
								Metadata: map[string]any{
									a2aDataPartMetaTypeKey:        a2aDataPartTypeFunctionCall,
									a2aDataPartMetaLongRunningKey: true,
								},
							},
						},
					},
					{
						ID: "artifact-2",
						Parts: []*a2a.Part{
							{
								Content: a2a.Data{Value: map[string]any{"id": "tool_2", "name": "GetNews", "args": map[string]any{"topic": "tech"}}},
								Metadata: map[string]any{
									a2aDataPartMetaTypeKey:        a2aDataPartTypeFunctionCall,
									a2aDataPartMetaLongRunningKey: true,
								},
							},
						},
					},
				},
				Status: a2a.TaskStatus{State: a2a.TaskStateInputRequired},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{
						{Text: "Checking weather..."},
						{FunctionCall: &genai.FunctionCall{ID: "tool_1", Name: "GetWeather", Args: map[string]any{"city": "London"}}},
						{FunctionCall: &genai.FunctionCall{ID: "tool_2", Name: "GetNews", Args: map[string]any{"topic": "tech"}}},
					}, genai.RoleModel),
					CustomMetadata: map[string]any{
						customMetaTaskIDKey:    string(taskID),
						customMetaContextIDKey: contextID,
					},
					TurnComplete: true,
				},
				LongRunningToolIDs: []string{"tool_1", "tool_2"},
				Author:             agentName,
				Branch:             branch,
			},
		},
		{
			name: "failed task with single-part text status",
			input: &a2a.Task{
				ID:        taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State:   a2a.TaskStateFailed,
					Message: &a2a.Message{Parts: a2a.ContentParts{a2a.NewTextPart("failed with an error")}},
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content:        genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("failed with an error")}, genai.RoleModel),
					ErrorMessage:   "failed with an error",
					CustomMetadata: map[string]any{customMetaTaskIDKey: string(taskID), customMetaContextIDKey: contextID},
					TurnComplete:   true,
				},
				Author:  agentName,
				Branch:  branch,
				Actions: session.EventActions{SkipSummarization: true},
			},
		},
		{
			name: "completed task with single-part text status",
			input: &a2a.Task{
				ID:        taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State:   a2a.TaskStateCompleted,
					Message: &a2a.Message{Parts: a2a.ContentParts{a2a.NewTextPart("failed with an error")}},
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content:        genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("failed with an error")}, genai.RoleModel),
					CustomMetadata: map[string]any{customMetaTaskIDKey: string(taskID), customMetaContextIDKey: contextID},
					TurnComplete:   true,
				},
				Author:  agentName,
				Branch:  branch,
				Actions: session.EventActions{SkipSummarization: true},
			},
		},
		{
			name: "failed task with a multi-part status",
			input: &a2a.Task{
				ID:        taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State: a2a.TaskStateFailed,
					Message: a2a.NewMessage(a2a.MessageRoleAgent,
						a2a.NewTextPart("failed with an error"),
						a2a.NewTextPart("extra details"),
					),
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					ErrorMessage: "failed with an error",
					Content: genai.NewContentFromParts([]*genai.Part{
						genai.NewPartFromText("failed with an error"),
						genai.NewPartFromText("extra details"),
					}, genai.RoleModel),
					CustomMetadata: map[string]any{customMetaTaskIDKey: string(taskID), customMetaContextIDKey: contextID},
					TurnComplete:   true,
				},
				Author:  agentName,
				Branch:  branch,
				Actions: session.EventActions{SkipSummarization: true},
			},
		},
		{
			name: "failed task status with a multi-part status",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State: a2a.TaskStateFailed,
					Message: a2a.NewMessage(a2a.MessageRoleAgent,
						a2a.NewTextPart("failed with an error"),
						a2a.NewDataPart(map[string]any{"structured": true}),
					),
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					ErrorMessage: "failed with an error",
					Content: genai.NewContentFromParts([]*genai.Part{
						genai.NewPartFromText("failed with an error"),
						{InlineData: &genai.Blob{
							Data:     []byte(`<a2a_datapart_json>{"structured":true}</a2a_datapart_json>`),
							MIMEType: "text/plain",
						}},
					}, genai.RoleModel),
					CustomMetadata: map[string]any{customMetaTaskIDKey: string(taskID), customMetaContextIDKey: contextID},
					TurnComplete:   true,
				},
				Author: agentName,
				Branch: branch,
			},
		},
		{
			name: "failed task status metadataIsErrMessageKey not in content",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State: a2a.TaskStateFailed,
					Message: a2a.NewMessage(a2a.MessageRoleAgent,
						&a2a.Part{Content: a2a.Text("failed with an error"), Metadata: map[string]any{metadataIsErrMessageKey: true}},
						a2a.NewTextPart("extra details"),
					),
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					ErrorMessage:   "failed with an error",
					Content:        genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("extra details")}, genai.RoleModel),
					CustomMetadata: map[string]any{customMetaTaskIDKey: string(taskID), customMetaContextIDKey: contextID},
					TurnComplete:   true,
				},
				Author: agentName,
				Branch: branch,
			},
		},
		{
			name: "input-required task status with err message and long-running tool",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State: a2a.TaskStateFailed,
					Message: a2a.NewMessage(a2a.MessageRoleAgent,
						&a2a.Part{Content: a2a.Text("requesting input"), Metadata: map[string]any{metadataIsErrMessageKey: true}},
						func() *a2a.Part {
							p := a2a.NewDataPart(map[string]any{"id": "tool_lr", "name": "LongRunning", "args": map[string]any{}})
							p.Metadata = map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeFunctionCall, a2aDataPartMetaLongRunningKey: true}
							return p
						}(),
					),
				},
			},
			want: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromParts([]*genai.Part{
						{FunctionCall: &genai.FunctionCall{ID: "tool_lr", Name: "LongRunning", Args: map[string]any{}}},
					}, genai.RoleModel),
					ErrorMessage:   "requesting input",
					CustomMetadata: map[string]any{customMetaTaskIDKey: string(taskID), customMetaContextIDKey: contextID},
					TurnComplete:   true,
				},
				LongRunningToolIDs: []string{"tool_lr"},
				Author:             agentName,
				Branch:             branch,
			},
		},
	}

	ignoreFields := []cmp.Option{
		cmpopts.IgnoreFields(session.Event{}, "ID"),
		cmpopts.IgnoreFields(session.Event{}, "Timestamp"),
		cmpopts.IgnoreFields(session.Event{}, "InvocationID"),
		cmpopts.IgnoreFields(session.EventActions{}, "StateDelta"),
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Branch: branch, Agent: a2aAgent})
			got, err := ToSessionEvent(ictx, tc.input)
			if err != nil {
				t.Errorf("ToSessionEvent() error = %v, want nil", err)
			}
			if diff := cmp.Diff(tc.want, got, ignoreFields...); diff != "" {
				t.Errorf("ToSessionEvent() wrong result (+got,-want)\ngot = %v\nwant = %v\ndiff = %s", got, tc.want, diff)
			}
		})
	}
}

func TestToSessionEventWithParts_NilResultFiltered(t *testing.T) {
	taskID, contextID, branch, agentName := a2a.NewTaskID(), a2a.NewContextID(), "main", "a2a agent"
	a2aAgent, err := agent.New(agent.Config{Name: agentName})
	if err != nil {
		t.Fatalf("failed to create an agent: %v", err)
	}

	keepPart := a2a.NewTextPart("KEEP")
	dropPart := a2a.NewTextPart("DROP")

	filterConverter := func(ctx context.Context, ev a2a.Event, p *a2a.Part) (*genai.Part, error) {
		if p.Text() == "DROP" {
			return nil, nil
		}
		return ToGenAIPart(p)
	}

	testCases := []struct {
		name  string
		input a2a.Event
	}{
		{
			name: "task event",
			input: &a2a.Task{
				ID:        taskID,
				ContextID: contextID,
				Artifacts: []*a2a.Artifact{{Parts: []*a2a.Part{keepPart, dropPart}}},
				Status: a2a.TaskStatus{
					State:   a2a.TaskStateCompleted,
					Message: &a2a.Message{Parts: []*a2a.Part{keepPart, dropPart}},
				},
			},
		},
		{
			name: "message event",
			input: &a2a.Message{
				Parts: []*a2a.Part{keepPart, dropPart},
			},
		},
		{
			name: "artifact update event",
			input: &a2a.TaskArtifactUpdateEvent{
				Artifact: &a2a.Artifact{Parts: []*a2a.Part{keepPart, dropPart}},
			},
		},
		{
			name: "status update event",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID:    taskID,
				ContextID: contextID,
				Status: a2a.TaskStatus{
					State:   a2a.TaskStateCompleted,
					Message: &a2a.Message{Parts: []*a2a.Part{keepPart, dropPart}},
				},
			},
		},
	}

	ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Branch: branch, Agent: a2aAgent})

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ToSessionEventWithParts(ictx, tc.input, filterConverter)
			if err != nil {
				t.Fatalf("ToSessionEventWithParts() error = %v", err)
			}
			if got == nil {
				t.Fatal("got event is nil, expected valid event with filtered parts")
			}

			parts := got.LLMResponse.Content.Parts
			for _, p := range parts {
				if p == nil {
					t.Fatalf("got nil part, want it filtered out.")
				}
				if p.Text != "KEEP" {
					t.Errorf("got %s, want 'KEEP'", p.Text)
				}
			}
		})
	}
}

// TestToSessionEventWithParts_TransferToAgentAlwaysRedacted verifies that a
// remote A2A peer's transfer_to_agent metadata is never restored by this
// conversion layer, regardless of caller. A caller that has made its own
// trust decision about the remote peer restores it explicitly afterwards,
// using TransferToAgentFromMeta -- see
// remoteagent.A2AConfig.AllowTransferToAgent.
func TestToSessionEventWithParts_TransferToAgentAlwaysRedacted(t *testing.T) {
	branch, agentName := "main", "a2a agent"
	a2aAgent, err := agent.New(agent.Config{Name: agentName})
	if err != nil {
		t.Fatalf("failed to create an agent: %v", err)
	}
	ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Branch: branch, Agent: a2aAgent})

	input := &a2a.Message{
		Parts: a2a.ContentParts{a2a.NewTextPart("foo")},
		Metadata: map[string]any{
			metadataTransferToAgentKey: "a-2",
			metadataEscalateKey:        true,
		},
	}

	got, err := ToSessionEventWithParts(ictx, input, nil)
	if err != nil {
		t.Fatalf("ToSessionEventWithParts() error = %v", err)
	}
	want := session.EventActions{Escalate: true}
	if diff := cmp.Diff(want, got.Actions); diff != "" {
		t.Errorf("Actions wrong result (+got,-want)\ndiff = %s", diff)
	}
}

func TestTransferToAgentFromMeta(t *testing.T) {
	if got, ok := TransferToAgentFromMeta(nil); ok || got != "" {
		t.Errorf("TransferToAgentFromMeta(nil) = (%q, %v), want (\"\", false)", got, ok)
	}
	if got, ok := TransferToAgentFromMeta(map[string]any{}); ok || got != "" {
		t.Errorf("TransferToAgentFromMeta(empty) = (%q, %v), want (\"\", false)", got, ok)
	}
	meta := map[string]any{metadataTransferToAgentKey: "a-2"}
	if got, ok := TransferToAgentFromMeta(meta); !ok || got != "a-2" {
		t.Errorf("TransferToAgentFromMeta(meta) = (%q, %v), want (\"a-2\", true)", got, ok)
	}
}

// TestToSessionEvent_EmptyTextPart checks that a peer's empty text part, which
// adk-python sends for a model's empty text part, does not fail the whole
// event.
func TestToSessionEvent_EmptyTextPart(t *testing.T) {
	a2aAgent, err := agent.New(agent.Config{Name: "a2a agent"})
	if err != nil {
		t.Fatalf("failed to create an agent: %v", err)
	}
	ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: a2aAgent})

	input := &a2a.Message{Parts: a2a.ContentParts{a2a.NewTextPart("foo"), a2a.NewTextPart("")}}
	got, err := ToSessionEvent(ictx, input)
	if err != nil {
		t.Fatalf("ToSessionEvent() error = %v, want nil", err)
	}
	want := []*genai.Part{{Text: "foo"}, {Text: ""}}
	if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
		t.Errorf("ToSessionEvent() parts mismatch (-want +got):\n%s", diff)
	}
}

// TestToSessionEvent_finalResponseByTaskState pins that a completed, failed
// or canceled task is the remote agent's final response even when its
// artifacts replay the tool calls the peer made, as an ADK peer's do. Without
// SkipSummarization those function call and response parts make
// IsFinalResponse report false: the event is still emitted, but an LLM parent
// calls its model again after the remote reply, and a workflow agent node
// wrapping the remote agent gets no output. adk-python sets
// skip_summarization for the same three states with parts
// (to_adk_event.py, convert_a2a_task_to_event). Rejected and auth-required
// tasks are not final here, as in Python, although a2a-go counts rejected as
// terminal.
func TestToSessionEvent_finalResponseByTaskState(t *testing.T) {
	t.Parallel()
	a2aAgent, err := agent.New(agent.Config{Name: "a2a agent"})
	if err != nil {
		t.Fatalf("failed to create an agent: %v", err)
	}
	toolParts := func() a2a.ContentParts {
		call := a2a.NewDataPart(map[string]any{"id": "call-1", "name": "get_weather", "args": map[string]any{"city": "Warsaw"}})
		call.Metadata = map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeFunctionCall}
		resp := a2a.NewDataPart(map[string]any{"id": "call-1", "name": "get_weather", "response": map[string]any{"temp": "20C"}})
		resp.Metadata = map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeFunctionResponse}
		return a2a.ContentParts{call, resp, a2a.NewTextPart("It is 20C in Warsaw.")}
	}

	tests := []struct {
		state     a2a.TaskState
		wantFinal bool
	}{
		{state: a2a.TaskStateCompleted, wantFinal: true},
		{state: a2a.TaskStateFailed, wantFinal: true},
		{state: a2a.TaskStateCanceled, wantFinal: true},
		{state: a2a.TaskStateRejected, wantFinal: false},
		{state: a2a.TaskStateAuthRequired, wantFinal: false},
		{state: a2a.TaskStateWorking, wantFinal: false},
	}
	for _, tc := range tests {
		t.Run(string(tc.state), func(t *testing.T) {
			t.Parallel()
			ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: a2aAgent})
			task := &a2a.Task{
				ID:        a2a.NewTaskID(),
				ContextID: a2a.NewContextID(),
				Artifacts: []*a2a.Artifact{{ID: a2a.NewArtifactID(), Parts: toolParts()}},
				Status:    a2a.TaskStatus{State: tc.state},
			}
			got, err := ToSessionEvent(ctx, task)
			if err != nil {
				t.Fatalf("ToSessionEvent() error = %v", err)
			}
			if got == nil {
				t.Fatal("ToSessionEvent() = nil, want an event")
			}
			if final := got.IsFinalResponse(); final != tc.wantFinal {
				t.Errorf("IsFinalResponse() = %v, want %v (SkipSummarization = %v)", final, tc.wantFinal, got.Actions.SkipSummarization)
			}
		})
	}
}

// A2A has no way to delete an artifact, so an ADK executor overwrites its
// partial artifact when a run ends and marks it as reset. Any other partial
// artifact may hold the only copy of the agent's output.
func TestToSessionEvent_partialArtifactInTask(t *testing.T) {
	t.Parallel()
	a2aAgent, err := agent.New(agent.Config{Name: "a2a agent"})
	if err != nil {
		t.Fatalf("failed to create an agent: %v", err)
	}
	partial := func(part *a2a.Part) *a2a.Artifact {
		return &a2a.Artifact{Metadata: map[string]any{metadataPartialKey: true}, Parts: a2a.ContentParts{part}}
	}
	emptyData := func() *a2a.Artifact { return partial(a2a.NewDataPart(map[string]any{})) }
	reset := func() *a2a.Artifact {
		artifact := emptyData()
		artifact.Metadata[metadataPartialResetKey] = true
		return artifact
	}
	answer := &a2a.Artifact{Parts: a2a.ContentParts{a2a.NewTextPart("Hello")}}
	emptyFile := genai.NewPartFromBytes([]byte("<a2a_datapart_json>{}</a2a_datapart_json>"), "text/plain")

	tests := []struct {
		name      string
		state     a2a.TaskState
		artifacts []*a2a.Artifact
		want      *genai.Content
		wantNil   bool
	}{
		{
			name:      "reset before the answer",
			state:     a2a.TaskStateCompleted,
			artifacts: []*a2a.Artifact{reset(), answer},
			want:      genai.NewContentFromText("Hello", genai.RoleModel),
		},
		{
			name:      "only a reset in a completed task",
			state:     a2a.TaskStateCompleted,
			artifacts: []*a2a.Artifact{reset()},
		},
		{
			name:      "only a reset in a working task",
			state:     a2a.TaskStateWorking,
			artifacts: []*a2a.Artifact{reset()},
			wantNil:   true,
		},
		{
			name:      "empty data without the reset key",
			state:     a2a.TaskStateCompleted,
			artifacts: []*a2a.Artifact{emptyData(), answer},
			want:      genai.NewContentFromParts([]*genai.Part{emptyFile, {Text: "Hello"}}, genai.RoleModel),
		},
		{
			name:      "partial text in a canceled task",
			state:     a2a.TaskStateCanceled,
			artifacts: []*a2a.Artifact{partial(a2a.NewTextPart("Draft"))},
			want:      genai.NewContentFromText("Draft", genai.RoleModel),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: a2aAgent})
			got, err := ToSessionEvent(ctx, &a2a.Task{
				ID:        a2a.NewTaskID(),
				ContextID: a2a.NewContextID(),
				Artifacts: tc.artifacts,
				Status:    a2a.TaskStatus{State: tc.state},
			})
			if err != nil {
				t.Fatalf("ToSessionEvent() error = %v", err)
			}
			if (got == nil) != tc.wantNil {
				t.Fatalf("ToSessionEvent() = %v, want nil: %t", got, tc.wantNil)
			}
			if got == nil {
				return
			}
			if diff := cmp.Diff(tc.want, got.Content); diff != "" {
				t.Errorf("ToSessionEvent() wrong content (+got,-want):\n%s", diff)
			}
		})
	}
}

func TestArtifactUpdateEventToEvent_NilArtifact(t *testing.T) {
	t.Parallel()
	a2aAgent, err := agent.New(agent.Config{Name: "a2a agent"})
	if err != nil {
		t.Fatalf("failed to create an agent: %v", err)
	}
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: a2aAgent})
	got, err := artifactUpdateEventToEvent(ctx, &a2a.TaskArtifactUpdateEvent{Artifact: nil}, nil)
	if err != nil || got != nil {
		t.Fatalf("artifactUpdateEventToEvent(nil Artifact) = (%v, %v), want (nil, nil)", got, err)
	}
}

func TestWithoutPartialArtifacts_SkipsNilAndPartial(t *testing.T) {
	t.Parallel()
	keep := &a2a.Artifact{ID: "keep"}
	partial := &a2a.Artifact{ID: "partial", Metadata: map[string]any{metadataPartialKey: true}}
	got := WithoutPartialArtifacts([]*a2a.Artifact{nil, partial, keep})
	if len(got) != 1 || got[0] != keep {
		t.Fatalf("WithoutPartialArtifacts() = %v, want [%v]", got, keep)
	}
}
