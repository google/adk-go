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

//go:generate go test -httprecord=.*

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/httprr"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

const (
	approvalToolName            = "request_approval"
	modelTextRequiresApproval   = "need to request approval first!"
	modelTextWaitingForApproval = "waiting for user's approval..."
	modelTextTaskComplete       = "Task complete!"

	transferToolName      = "transfer_to_agent"
	modelTextRootTransfer = "transferring... please hold... beepboop..."
)

type approvalStatus string

var (
	approvalStatusPending  approvalStatus = "pending"
	approvalStatusApproved approvalStatus = "approved"
	approvalStatusVerified approvalStatus = "verified"
)

type approval struct {
	Status   approvalStatus `json:"status"`
	TicketID string         `json:"ticket_id"`
}

/**
 * a2aclient -> a2aserver -> adka2a.Executor -> llmagent with a long running tool
 */
func TestA2AInputRequired(t *testing.T) {
	testCases := []struct {
		name                    string
		tool                    tool.Tool
		createApproval          func(t *testing.T, toolCall *genai.FunctionCall, pendingResponse *genai.FunctionResponse) *genai.Part
		wantFirstArtifactParts  a2a.ContentParts
		wantSecondArtifactParts a2a.ContentParts
	}{
		{
			name: "long-running",
			tool: newLongRunningTool(t),
			createApproval: func(t *testing.T, toolCall *genai.FunctionCall, pendingResponse *genai.FunctionResponse) *genai.Part {
				return createLongRunningToolApproval(t, pendingResponse)
			},
			wantFirstArtifactParts: a2a.ContentParts{
				a2a.NewTextPart(modelTextRequiresApproval),
				a2a.NewTextPart(modelTextWaitingForApproval),
			},
			wantSecondArtifactParts: a2a.ContentParts{a2a.NewTextPart(modelTextTaskComplete)},
		},
		{
			name: "tool confirmation",
			tool: newToolConfirmation(t),
			createApproval: func(t *testing.T, toolCall *genai.FunctionCall, pendingResponse *genai.FunctionResponse) *genai.Part {
				return createToolConfirmationApproval(t, toolCall)
			},
			wantFirstArtifactParts: a2a.ContentParts{
				a2a.NewTextPart(modelTextRequiresApproval),
				func() *a2a.Part {
					p := a2a.NewDataPart(map[string]any{"name": approvalToolName})
					p.SetMeta(adka2a.ToA2AMetaKey("is_long_running"), false)
					p.SetMeta(adka2a.ToA2AMetaKey("type"), "function_call")
					return p
				}(),
				func() *a2a.Part {
					p := a2a.NewDataPart(map[string]any{
						"name":     approvalToolName,
						"response": map[string]any{"status": string(approvalStatusPending)},
					})
					p.SetMeta(adka2a.ToA2AMetaKey("type"), "function_response")
					return p
				}(),
			},
			wantSecondArtifactParts: a2a.ContentParts{
				func() *a2a.Part {
					p := a2a.NewDataPart(map[string]any{
						"name":     approvalToolName,
						"response": map[string]any{"status": string(approvalStatusVerified)},
					})
					p.SetMeta(adka2a.ToA2AMetaKey("type"), "function_response")
					return p
				}(),
				a2a.NewTextPart(modelTextTaskComplete),
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// Server
			inputRequestingAgent := newInputRequestingAgent(t, "agent-b", tc.tool)
			executor := newAgentExecutor(inputRequestingAgent, nil, adka2a.OutputArtifactPerRun, false)
			server := startA2AServer(executor)
			defer server.Close()

			// Client
			client := newA2AClient(t, server)

			// Initial message triggers input required
			taskContent := "Perform important task!"
			msg1 := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart(taskContent))
			task1 := mustSendMessage(t, client, msg1)
			if task1.Status.State != a2a.TaskStateInputRequired {
				t.Fatalf("client.SendMessage(Initial) result state = %q, want %q", task1.Status.State, a2a.TaskStateInputRequired)
			}
			if len(task1.Artifacts) != 1 {
				t.Fatalf("len(task.Artifacts) = %d, want 1", len(task1.Artifacts))
			}

			// Incomplete followup keeps the task in input-required
			incompleteFollowupText := "Is it really necessary?"
			msg2 := a2a.NewMessageForTask(a2a.MessageRoleUser, task1, a2a.NewTextPart(incompleteFollowupText))
			task2 := mustSendMessage(t, client, msg2)
			if task2.Status.State != a2a.TaskStateInputRequired {
				t.Fatalf("client.SendMessage(IncompleteInput) result state = %q, want %q", task2.Status.State, a2a.TaskStateInputRequired)
			}
			if len(task2.Artifacts) != 1 {
				t.Fatalf("len(task.Artifacts) = %d, want 1", len(task2.Artifacts))
			}

			// Required input gets delivered

			// Verify that error message is present
			if len(task2.Status.Message.Parts) < 2 {
				t.Fatalf("task2.Status.Message.Parts len = %d; want >= 2", len(task2.Status.Message.Parts))
			}
			// The last part should be the error message
			lastPart := task2.Status.Message.Parts[len(task2.Status.Message.Parts)-1]
			text := lastPart.Text()
			if text == "" {
				t.Fatalf("last part is not TextPart")
			}
			if !strings.Contains(text, "no input provided") {
				t.Errorf("last part text = %q; want it to contain 'no input provided'", text)
			}

			// Another incomplete followup should not accumulate error messages
			msg2a := a2a.NewMessageForTask(a2a.MessageRoleUser, task1, a2a.NewTextPart("Still debating?"))
			task2a := mustSendMessage(t, client, msg2a)
			if task2a.Status.State != a2a.TaskStateInputRequired {
				t.Fatalf("client.SendMessage(IncompleteInput 2) result state = %q, want %q", task2a.Status.State, a2a.TaskStateInputRequired)
			}

			// Count validation errors in parts
			validationErrors := 0
			for _, p := range task2a.Status.Message.Parts {
				if strings.Contains(p.Text(), "no input provided") {
					validationErrors++
				}
			}
			if validationErrors != 1 {
				t.Errorf("validationErrors count = %d; want 1", validationErrors)
			}

			// Check for adk_request_confirmation
			toolCall, pendingResponse := findLongRunningCall(t, toGenaiParts(t, task2.Status.Message.Parts))
			approvedResponse := tc.createApproval(t, toolCall, pendingResponse)

			msg3 := a2a.NewMessageForTask(a2a.MessageRoleUser, task2,
				a2a.NewTextPart("LGTM"),
				toA2AParts(t, []*genai.Part{approvedResponse}, []string{toolCall.ID})[0],
			)
			task3 := mustSendMessage(t, client, msg3)
			if task3.Status.State != a2a.TaskStateCompleted {
				t.Fatalf("client.SendMessage(IncompleteInput) result state = %q, want %q", task3.Status.State, a2a.TaskStateCompleted)
			}

			// Verify the final task state
			opts := []cmp.Option{
				cmpopts.EquateEmpty(),
				cmpopts.IgnoreMapEntries(func(k string, v any) bool { return strings.HasSuffix(k, "id") }),
				cmpopts.IgnoreFields(a2a.Message{}, "ID"),
			}
			if len(task3.Artifacts) != 2 {
				t.Fatalf("len(task.Artifacts) = %d, want 2", len(task3.Artifacts))
			}

			gotHistory := task3.History
			wantHistory := []*a2a.Message{msg1, task1.Status.Message, msg2, task2.Status.Message, msg2a, task2a.Status.Message, msg3}
			if diff := cmp.Diff(wantHistory, gotHistory, opts...); diff != "" {
				t.Fatalf("unexpected history (+got,-want) diff:\n%s", diff)
			}

			gotFirstArtifactParts := adka2a.WithoutPartialArtifacts(task3.Artifacts)[0].Parts
			if diff := cmp.Diff(tc.wantFirstArtifactParts, gotFirstArtifactParts, opts...); diff != "" {
				t.Fatalf("unexpected artifact parts (+got,-want) diff:\n%s", diff)
			}

			gotSecondArtifactParts := task3.Artifacts[1].Parts
			if diff := cmp.Diff(tc.wantSecondArtifactParts, gotSecondArtifactParts, opts...); diff != "" {
				t.Fatalf("unexpected artifact parts (+got,-want) diff:\n%s", diff)
			}
		})
	}
}

func TestA2ARunnerResumesMixedFunctionResponses(t *testing.T) {
	for _, name := range []string{"peer-first", "local-first"} {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			peer := newInputRequestingAgent(t, "peer", newLongRunningTool(t))
			server := startA2AServer(newAgentExecutor(peer, nil, adka2a.OutputArtifactPerRun, false))
			defer server.Close()
			client := newA2AClient(t, server)
			defer func() {
				if err := client.Destroy(); err != nil {
					t.Errorf("client.Destroy() error = %v", err)
				}
			}()

			var taskID a2a.TaskID
			defer func() {
				if taskID == "" {
					return
				}
				cleanupCtx, cleanupCancel := context.WithTimeout(context.WithoutCancel(ctx), time.Second)
				defer cleanupCancel()
				task, err := client.GetTask(cleanupCtx, &a2a.GetTaskRequest{ID: taskID})
				if err == nil && task.Status.State.Terminal() {
					return
				}
				if _, err := client.CancelTask(cleanupCtx, &a2a.CancelTaskRequest{ID: taskID}); err != nil {
					t.Errorf("cleanup CancelTask() error = %v", err)
				}
			}()

			remote := newA2ARemoteAgent(t, "remote", server)
			store := session.InMemoryService()
			created, err := store.Create(ctx, &session.CreateRequest{AppName: "local", UserID: "user"})
			if err != nil {
				t.Fatalf("store.Create() error = %v", err)
			}
			r, err := runner.New(runner.Config{AppName: "local", Agent: remote, SessionService: store})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}
			config := agent.RunConfig{StreamingMode: agent.StreamingModeNone}
			var pending *genai.FunctionResponse
			for event, err := range r.Run(ctx, "user", created.Session.ID(), genai.NewContentFromText("perform task", genai.RoleUser), config) {
				if err != nil {
					t.Fatalf("initial Run() error = %v", err)
				}
				if event.ErrorMessage != "" {
					t.Fatalf("initial Run() reported error: %s", event.ErrorMessage)
				}
				if id, _ := adka2a.GetA2ATaskInfo(event); id != "" {
					taskID = id
				}
				for _, response := range utils.FunctionResponses(event.Content) {
					if response.Name == approvalToolName {
						pending = response
					}
				}
			}
			if pending == nil || taskID == "" {
				t.Fatal("initial Run() did not expose a pending remote tool and task")
			}
			before, err := client.GetTask(ctx, &a2a.GetTaskRequest{ID: taskID})
			if err != nil || before.Status.State != a2a.TaskStateInputRequired {
				t.Fatalf("initial remote task is not input-required: %v", err)
			}

			local := genai.NewPartFromFunctionResponse("local_tool", map[string]any{"ok": true})
			local.FunctionResponse.ID = "fc-local"
			parts := []*genai.Part{createLongRunningToolApproval(t, pending), local}
			if name == "local-first" {
				parts[0], parts[1] = parts[1], parts[0]
			}
			completed := false
			for event, err := range r.Run(ctx, "user", created.Session.ID(), genai.NewContentFromParts(parts, genai.RoleUser), config) {
				if err != nil {
					t.Errorf("resume Run() error = %v", err)
					break
				}
				if event.ErrorMessage != "" {
					t.Errorf("resume Run() reported error: %s", event.ErrorMessage)
				}
				if event.Content != nil {
					for _, part := range event.Content.Parts {
						completed = completed || part.Text == modelTextTaskComplete
					}
				}
			}
			if !completed {
				t.Error("Runner did not receive the remote task's completion result")
			}
			after, err := client.GetTask(ctx, &a2a.GetTaskRequest{ID: taskID})
			if err != nil {
				t.Fatalf("GetTask() after resume error = %v", err)
			}
			if after.Status.State != a2a.TaskStateCompleted {
				t.Errorf("original remote task state = %q, want %q", after.Status.State, a2a.TaskStateCompleted)
			}
		})
	}
}

// assertADKExtensionMeta fails unless meta carries the ADK A2A extension key.
func assertADKExtensionMeta(t *testing.T, subject string, meta map[string]any) {
	t.Helper()
	got, ok := meta[adka2a.ADKExtensionURI]
	if !ok {
		t.Errorf("%s: metadata is missing key %q, got keys %v", subject, adka2a.ADKExtensionURI, slices.Sorted(maps.Keys(meta)))
		return
	}
	if got != true {
		t.Errorf("%s: metadata[%q] = %v, want true", subject, adka2a.ADKExtensionURI, got)
	}
}

// The ADK A2A extension tells clients that a response spreads content across
// task artifacts and the status message, the latter carrying long-running
// function calls. A client that doesn't see it may read artifacts exclusively
// and miss the long-running call of an input-required task, which is what makes
// an ADK Python client synthesize a mock function call in its place.
// See https://github.com/google/adk-go/issues/913.
//
// Clients read the extension off a2a.Task.Metadata, so the assertions here are
// on round-tripped tasks rather than on the events the executor emits: only
// task status update metadata is merged into the task by a2a.
func TestA2ATaskCarriesADKExtensionMeta(t *testing.T) {
	t.Parallel()

	inputRequestingAgent := newInputRequestingAgent(t, "agent-b", newLongRunningTool(t))
	server := startA2AServer(newAgentExecutor(inputRequestingAgent, nil, adka2a.OutputArtifactPerRun, false))
	defer server.Close()
	client := newA2AClient(t, server)

	msg1 := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Perform important task!"))
	task1 := mustSendMessage(t, client, msg1)
	if task1.Status.State != a2a.TaskStateInputRequired {
		t.Fatalf("client.SendMessage(Initial) result state = %q, want %q", task1.Status.State, a2a.TaskStateInputRequired)
	}
	// The regressing case: the long-running call lives in the status message,
	// while the artifacts hold the model's text.
	assertADKExtensionMeta(t, "input-required task", task1.Metadata)

	toolCall, pendingResponse := findLongRunningCall(t, toGenaiParts(t, task1.Status.Message.Parts))
	approval := createLongRunningToolApproval(t, pendingResponse)
	msg2 := a2a.NewMessageForTask(a2a.MessageRoleUser, task1,
		a2a.NewTextPart("LGTM"),
		toA2AParts(t, []*genai.Part{approval}, []string{toolCall.ID})[0],
	)
	task2 := mustSendMessage(t, client, msg2)
	if task2.Status.State != a2a.TaskStateCompleted {
		t.Fatalf("client.SendMessage(Approval) result state = %q, want %q", task2.Status.State, a2a.TaskStateCompleted)
	}
	// The extension describes every response, not just input-required ones, and
	// it has to survive the follow-up turn that resolves the task.
	assertADKExtensionMeta(t, "completed task", task2.Metadata)
}

// A streaming client re-reads the extension from the task it aggregates as each
// item arrives, and a2a only merges task status update metadata into that task.
// Marking the final update alone would leave everything before it, up to and
// including the switch to input-required, read the legacy way.
func TestA2ATaskCarriesADKExtensionMetaWhenStreaming(t *testing.T) {
	t.Parallel()

	inputRequestingAgent := newInputRequestingAgent(t, "agent-b", newLongRunningTool(t))
	server := startA2AServer(newAgentExecutor(inputRequestingAgent, nil, adka2a.OutputArtifactPerRun, false))
	defer server.Close()
	client := newA2AClient(t, server)

	msg := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Perform important task!"))
	statusUpdates := 0
	for event, err := range client.SendStreamingMessage(t.Context(), &a2a.SendMessageRequest{Message: msg}) {
		if err != nil {
			t.Fatalf("client.SendStreamingMessage() error = %v", err)
		}
		switch v := event.(type) {
		case *a2a.Task:
			assertADKExtensionMeta(t, "submitted task", v.Metadata)
		case *a2a.TaskStatusUpdateEvent:
			statusUpdates++
			assertADKExtensionMeta(t, fmt.Sprintf("status update %d (%s)", statusUpdates, v.Status.State), v.Metadata)
		}
	}
	if statusUpdates == 0 {
		t.Fatal("client.SendStreamingMessage() produced no task status updates, want at least one")
	}
}

/**
 * a2aclient -> server A -> adka2a.Executor A ->-> llmagent with remote subagent ->
 * 		remotesubagent -> server B -> adka2a.Executor B -> llmagent with a long running tool
 */
func TestA2AMultiHopInputRequired(t *testing.T) {
	remoteAgentName := "remote-agent-B"
	testCases := []struct {
		name                    string
		tool                    tool.Tool
		createApproval          func(t *testing.T, toolCall *genai.FunctionCall, pendingResponse *genai.FunctionResponse) *genai.Part
		wantFirstArtifactParts  a2a.ContentParts
		wantSecondArtifactParts a2a.ContentParts
	}{
		{
			name: "long-running",
			tool: newLongRunningTool(t),
			createApproval: func(t *testing.T, toolCall *genai.FunctionCall, pendingResponse *genai.FunctionResponse) *genai.Part {
				return createLongRunningToolApproval(t, pendingResponse)
			},
			wantFirstArtifactParts: toA2AParts(t, []*genai.Part{
				genai.NewPartFromText(modelTextRootTransfer),
				genai.NewPartFromFunctionCall(transferToolName, map[string]any{"agent_name": remoteAgentName}),
				genai.NewPartFromFunctionResponse(transferToolName, map[string]any{"result": nil}),
				genai.NewPartFromText(modelTextRequiresApproval),
				genai.NewPartFromText(modelTextWaitingForApproval),
			}, []string{}),
			wantSecondArtifactParts: a2a.ContentParts{
				a2a.NewTextPart(modelTextTaskComplete),
			},
		},
		{
			name: "tool confirmation",
			tool: newToolConfirmation(t),
			createApproval: func(t *testing.T, toolCall *genai.FunctionCall, pendingResponse *genai.FunctionResponse) *genai.Part {
				return createToolConfirmationApproval(t, toolCall)
			},
			wantFirstArtifactParts: toA2AParts(t, []*genai.Part{
				genai.NewPartFromText(modelTextRootTransfer),
				genai.NewPartFromFunctionCall(transferToolName, map[string]any{"agent_name": remoteAgentName}),
				genai.NewPartFromFunctionResponse(transferToolName, map[string]any{"result": nil}),
				genai.NewPartFromText(modelTextRequiresApproval),
				genai.NewPartFromFunctionCall(approvalToolName, nil),
				genai.NewPartFromFunctionResponse(approvalToolName, map[string]any{"status": string(approvalStatusPending)}),
			}, []string{}),
			wantSecondArtifactParts: a2a.ContentParts{
				func() *a2a.Part {
					p := a2a.NewDataPart(map[string]any{
						"name":     approvalToolName,
						"response": map[string]any{"status": string(approvalStatusVerified)},
					})
					p.SetMeta(adka2a.ToA2AMetaKey("type"), "function_response")
					return p
				}(),
				a2a.NewTextPart(modelTextTaskComplete),
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			// Server B
			inputRequestingAgent := newInputRequestingAgent(t, "agent-b", tc.tool)
			executorB := newAgentExecutor(inputRequestingAgent, nil, adka2a.OutputArtifactPerEvent, false)
			serverB := startA2AServer(executorB)
			defer serverB.Close()

			// Server A
			remoteAgent := newA2ARemoteAgent(t, remoteAgentName, serverB)
			rootAgent := newRootAgent("root", remoteAgent)
			executorA := newAgentExecutor(rootAgent, nil, adka2a.OutputArtifactPerRun, false)
			serverA := startA2AServer(executorA)
			defer serverA.Close()

			// Client for Server A
			client := newA2AClient(t, serverA)

			// Initial message triggers input required
			msg1 := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Hello, perform important task!"))
			task1 := mustSendMessage(t, client, msg1)
			if task1.Status.State != a2a.TaskStateInputRequired {
				t.Fatalf("client.SendMessage(Initial) result state = %q, want %q", task1.Status.State, a2a.TaskStateInputRequired)
			}

			// Incomplete followup keeps the task in input-required
			msg2 := a2a.NewMessageForTask(a2a.MessageRoleUser, task1, a2a.NewTextPart("Is it really necessary?"))
			task2 := mustSendMessage(t, client, msg2)
			if task2.Status.State != a2a.TaskStateInputRequired {
				t.Fatalf("client.SendMessage(IncompleteInput) result state = %q, want %q", task2.Status.State, a2a.TaskStateInputRequired)
			}

			// Required input gets delivered
			toolCall, pendingResponse := findLongRunningCall(t, toGenaiParts(t, filterPartial(task2.Status.Message.Parts)))
			approvedResponse := tc.createApproval(t, toolCall, pendingResponse)
			msg3 := a2a.NewMessageForTask(a2a.MessageRoleUser, task2,
				a2a.NewTextPart("LGTM"),
				toA2AParts(t, []*genai.Part{approvedResponse}, nil)[0],
			)
			task3 := mustSendMessage(t, client, msg3)
			if task3.Status.State != a2a.TaskStateCompleted {
				t.Fatalf("client.SendMessage(IncompleteInput) result state = %q, want %q", task3.Status.State, a2a.TaskStateCompleted)
			}

			// Verify task on server A
			opts := []cmp.Option{
				cmpopts.EquateEmpty(),
				cmpopts.IgnoreMapEntries(func(k string, v any) bool {
					return strings.HasSuffix(k, "id")
				}),
			}
			gotHistory := task3.History
			wantHistory := []*a2a.Message{msg1, task1.Status.Message, msg2, task2.Status.Message, msg3}
			if diff := cmp.Diff(wantHistory, gotHistory, opts...); diff != "" {
				t.Fatalf("unexpected history (+got,-want) diff:\n%s", diff)
			}

			gotFirstArtifactParts := a2a.ContentParts(filterPartial(task3.Artifacts[0].Parts))
			if diff := cmp.Diff(tc.wantFirstArtifactParts, gotFirstArtifactParts, opts...); diff != "" {
				t.Fatalf("unexpected artifact parts (+got,-want) diff:\n%s", diff)
			}

			gotSecondArtifactParts := a2a.ContentParts(filterPartial(adka2a.WithoutPartialArtifacts(task3.Artifacts)[1].Parts))
			if diff := cmp.Diff(tc.wantSecondArtifactParts, gotSecondArtifactParts, opts...); diff != "" {
				t.Fatalf("unexpected artifact parts (+got,-want) diff:\n%s", diff)
			}
		})
	}
}

func TestA2ACleanupPropagation(t *testing.T) {
	remoteTaskIDChan, remoteCleanupCalledChan := make(chan a2a.TaskID, 1), make(chan struct{}, 2)
	// Artifact text the mock subagent streams; the cancel step keys off it.
	const remoteArtifactText = "remote-subagent-working"
	// Remote A2A server publishes a submitted task and start generating artifact updates
	// until it detects a context cancellation
	serverB := startA2AServer(&mockA2AExecutor{
		cancelFn: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
			return func(yield func(a2a.Event, error) bool) {
				yield(a2a.NewStatusUpdateEvent(reqCtx, a2a.TaskStateCanceled, nil), nil)
			}
		},
		executeFn: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
			return func(yield func(a2a.Event, error) bool) {
				remoteTaskIDChan <- reqCtx.TaskID
				if !yield(a2a.NewSubmittedTask(reqCtx, reqCtx.Message), nil) {
					return
				}
				for ctx.Err() == nil {
					if !yield(a2a.NewArtifactEvent(reqCtx, a2a.NewTextPart(remoteArtifactText)), nil) {
						return
					}
					time.Sleep(1 * time.Millisecond)
				}
				yield(a2a.NewStatusUpdateEvent(reqCtx, a2a.TaskStateCompleted, nil), nil)
			}
		},
		cleanupFn: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext, result a2a.SendMessageResult, cause error) {
			remoteCleanupCalledChan <- struct{}{}
		},
	})
	defer serverB.Close()

	// Root server connects to server B through remote subagent
	remoteAgentB := newA2ARemoteAgent(t, "remote-agent-b", serverB)
	rootA := newRootAgent("agent-b", remoteAgentB)
	executorCleanupCalledChan := make(chan struct{}, 2)
	executorA := adka2a.NewExecutor(adka2a.ExecutorConfig{
		OutputMode: adka2a.OutputArtifactPerRun,
		RunnerConfig: runner.Config{
			AppName:        rootA.Name(),
			SessionService: session.InMemoryService(),
			Agent:          rootA,
		},
		A2AExecutionCleanupCallback: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext, subAgentCards []*a2a.AgentCard, result a2a.SendMessageResult, cause error) {
			executorCleanupCalledChan <- struct{}{}
		},
	})
	serverA := startA2AServer(executorA)
	defer serverA.Close()

	client := newA2AClient(t, serverA)

	// Join the detached streaming/cancel goroutines before teardown; a late
	// t.Errorf from an in-flight RPC on a finished test would panic.
	var wg sync.WaitGroup
	t.Cleanup(wg.Wait)

	// remoteStreamingChan closes when the subagent's own output first reaches the client.
	statusUpdateEventChan := make(chan a2a.Event, 10)
	remoteStreamingChan := make(chan struct{})
	wg.Go(func() {
		defer close(statusUpdateEventChan)
		remoteStreaming := false
		msg := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("work"))
		for event, err := range client.SendStreamingMessage(t.Context(), &a2a.SendMessageRequest{Message: msg}) {
			if err != nil {
				t.Errorf("client.SendStreamingMessage() error = %v", err)
				return
			}
			if tau, ok := event.(*a2a.TaskArtifactUpdateEvent); ok {
				if !remoteStreaming && artifactContainsText(tau, remoteArtifactText) {
					remoteStreaming = true
					close(remoteStreamingChan)
				}
				continue
			}
			statusUpdateEventChan <- event
		}
	})

	// Cancel only after the subagent's output reaches the client: before that the
	// parent doesn't know the subagent task ID, so cancellation can't propagate.
	firstUpdate := testutil.AwaitValue(t, statusUpdateEventChan, "first status update")
	taskID := firstUpdate.TaskInfo().TaskID
	testutil.AwaitN(t, remoteStreamingChan, 1, "remote subagent streaming")
	cancelResultChan := make(chan *a2a.Task, 1)
	wg.Go(func() {
		defer close(cancelResultChan)
		task, err := client.CancelTask(t.Context(), &a2a.CancelTaskRequest{ID: taskID})
		if err != nil {
			t.Errorf("client.CancelTask() error = %v", err)
			return
		}
		cancelResultChan <- task
	})

	// Check the streaming message sender got a canceled state task in their response
	var lastStreamingUpdate a2a.Event
	for event := range statusUpdateEventChan {
		lastStreamingUpdate = event
	}
	if tu, ok := lastStreamingUpdate.(*a2a.TaskStatusUpdateEvent); ok {
		if tu.Status.State != a2a.TaskStateCanceled {
			t.Errorf("lastStreamingUpdate.Status.State = %q, want %q", tu.Status.State, a2a.TaskStateCanceled)
		}
	} else {
		t.Fatalf("type(lastStreamingUpdate) = %T, want *a2a.TaskStatusUpdateEvent", lastStreamingUpdate)
	}

	// Subagent cleanup fires twice: once for cancellation, once for execution.
	// A generous deadline avoids flaking under CPU contention.
	testutil.AwaitN(t, remoteCleanupCalledChan, 2, "remote cleanup")
	remoteTaskID := testutil.AwaitValue(t, remoteTaskIDChan, "server B remote task ID")
	testutil.AwaitN(t, executorCleanupCalledChan, 2, "executor cleanup")

	remoteClient := newA2AClient(t, serverB)
	remoteTask, err := remoteClient.GetTask(t.Context(), &a2a.GetTaskRequest{ID: remoteTaskID})
	if err != nil {
		t.Fatalf("remoteClient.GetTask() error = %v", err)
	}
	if remoteTask.Status.State != a2a.TaskStateCanceled {
		t.Errorf("remoteTask.Status.State = %q, want %q", remoteTask.Status.State, a2a.TaskStateCanceled)
	}

	// Join the cancel RPC so it can't log on t after the test returns.
	testutil.AwaitN(t, cancelResultChan, 1, "cancel task")
}

func artifactContainsText(tau *a2a.TaskArtifactUpdateEvent, substr string) bool {
	for _, p := range tau.Artifact.Parts {
		if strings.Contains(p.Text(), substr) {
			return true
		}
	}
	return false
}

func TestA2ASingleHopFinalResponse(t *testing.T) {
	testCases := []struct {
		name               string
		agentFn            func(*testing.T) agent.Agent
		sessionService     session.Service
		wantArtifactParts  a2a.ContentParts
		wantState          a2a.TaskState
		wantStatusText     string
		wantPartial        bool
		exposeErrorDetails bool
	}{
		{
			name: "streaming",
			agentFn: func(t *testing.T) agent.Agent {
				beep := newADKEventReplay(t, "beep", []*session.Event{
					{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Hello,", genai.RoleModel), Partial: true}},
					{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText(" I am beep!", genai.RoleModel), Partial: true, TurnComplete: true}},
					{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Hello, I am beep!", genai.RoleModel)}},
				})
				boop := newADKEventReplay(t, "boop", []*session.Event{
					{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("I am boop", genai.RoleModel), Partial: true}},
					{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText(". We are", genai.RoleModel), Partial: true}},
					{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("here to help!", genai.RoleModel), Partial: true, TurnComplete: true}},
					{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("I am boop. We are here to help!", genai.RoleModel)}},
				})
				return utils.Must(sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{beep, boop}},
				}))
			},
			wantState: a2a.TaskStateCompleted,
			wantArtifactParts: a2a.ContentParts{
				a2a.NewTextPart("Hello, I am beep!"),
				a2a.NewTextPart("I am boop. We are here to help!"),
			},
			wantPartial: true,
		},
		{
			name: "non-streaming",
			agentFn: func(t *testing.T) agent.Agent {
				beep := newADKEventReplay(t, "beep", []*session.Event{
					{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Hello, I am beep!", genai.RoleModel)}},
				})
				boop := newADKEventReplay(t, "boop", []*session.Event{
					{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("I am boop. We are here to help!", genai.RoleModel)}},
				})
				return utils.Must(sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{beep, boop}},
				}))
			},
			wantState: a2a.TaskStateCompleted,
			wantArtifactParts: a2a.ContentParts{
				a2a.NewTextPart("Hello, I am beep!"),
				a2a.NewTextPart("I am boop. We are here to help!"),
			},
		},
		{
			name: "internal error",
			agentFn: func(t *testing.T) agent.Agent {
				return utils.Must(agent.New(agent.Config{
					Name: "internal_error",
					Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {}
					},
				}))
			},
			sessionService:    failingCreateSessionService{Service: session.InMemoryService()},
			wantStatusText:    "agent run failed",
			wantState:         a2a.TaskStateFailed,
			wantArtifactParts: a2a.ContentParts{},
		},
		{
			name: "internal error with exposed details",
			agentFn: func(t *testing.T) agent.Agent {
				return utils.Must(agent.New(agent.Config{
					Name: "internal_error",
					Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {}
					},
				}))
			},
			sessionService:     failingCreateSessionService{Service: session.InMemoryService()},
			wantStatusText:     "failed to create a session: session creation failed",
			wantState:          a2a.TaskStateFailed,
			wantArtifactParts:  a2a.ContentParts{},
			exposeErrorDetails: true,
		},
		{
			name: "llm mid-response error response",
			agentFn: func(t *testing.T) agent.Agent {
				event := 0
				llmModel := newGeminiModel(t, "gemini-2.5-flash")
				return utils.Must(llmagent.New(llmagent.Config{
					Name:  "model-agent",
					Model: llmModel,
					AfterModelCallbacks: []llmagent.AfterModelCallback{
						func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
							if event < 2 {
								event++
								return nil, nil
							}
							return &model.LLMResponse{ErrorCode: "500", ErrorMessage: "Model Failed!"}, nil
						},
					},
					Instruction: "You are a helpful assistant.",
				}))
			},
			wantStatusText:    `llm error response (code 500): "Model Failed!"`,
			wantState:         a2a.TaskStateFailed,
			wantArtifactParts: a2a.ContentParts{},
			wantPartial:       true,
		},
		{
			name: "llm mid-response error",
			agentFn: func(t *testing.T) agent.Agent {
				event := 0
				llmModel := newGeminiModel(t, "gemini-2.5-flash")
				return utils.Must(llmagent.New(llmagent.Config{
					Name:  "model-agent",
					Model: llmModel,
					AfterModelCallbacks: []llmagent.AfterModelCallback{
						func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
							if event < 2 {
								event++
								return nil, nil
							}
							return nil, fmt.Errorf("connection error!")
						},
					},
					Instruction: "You are a helpful assistant.",
				}))
			},
			wantStatusText:    "agent run failed",
			wantState:         a2a.TaskStateFailed,
			wantArtifactParts: a2a.ContentParts{},
			wantPartial:       true,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			executor := newAgentExecutor(tc.agentFn(t), tc.sessionService, adka2a.OutputArtifactPerRun, tc.exposeErrorDetails)
			server := startA2AServer(executor)
			defer server.Close()

			client := newA2AClient(t, server)
			msg := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Tell me about the current weather"))
			task := mustSendMessage(t, client, msg)
			if task.Status.State != tc.wantState {
				t.Fatalf("client.SendMessage(Initial) result state = %q, want %q", task.Status.State, tc.wantState)
			}

			nonPartialArtifacts := adka2a.WithoutPartialArtifacts(task.Artifacts)
			wantResponse := len(tc.wantArtifactParts) > 0
			if wantResponse {
				if len(nonPartialArtifacts) != 1 {
					t.Fatalf("len(artifacts) = %d, want 1", len(nonPartialArtifacts))
				}
				if diff := cmp.Diff(tc.wantArtifactParts, nonPartialArtifacts[0].Parts); diff != "" {
					t.Fatalf("task wrong artifact parts (+got,-want) diff = %s", diff)
				}
			}

			if tc.wantStatusText != "" {
				if task.Status.Message == nil || len(task.Status.Message.Parts) != 1 {
					t.Fatalf("got status message = %v, want message with one part", task.Status.Message)
				}
				if got := task.Status.Message.Parts[0].Text(); got != tc.wantStatusText {
					t.Fatalf("got status message text = %q, want %q", got, tc.wantStatusText)
				}
			}

			if !tc.wantPartial {
				if wantResponse && len(task.Artifacts) != 1 {
					t.Fatalf("len(artifacts) = %d, want 1", len(task.Artifacts))
				}
				return
			}

			wantArtifactCount := 1
			if wantResponse {
				wantArtifactCount++
			}
			if wantResponse && len(task.Artifacts) != wantArtifactCount {
				t.Fatalf("len(artifacts) = %d, want %d", len(task.Artifacts), wantArtifactCount)
			}
			var partialArtifact *a2a.Artifact
			if adka2a.IsPartial(task.Artifacts[0].Metadata) {
				partialArtifact = task.Artifacts[0]
			} else {
				partialArtifact = task.Artifacts[1]
			}
			wantPartialParts := a2a.ContentParts{
				func() *a2a.Part {
					p := a2a.NewDataPart(map[string]any{})
					p.SetMeta(adka2a.ToA2AMetaKey("partial"), true)
					return p
				}(),
			}
			if diff := cmp.Diff(wantPartialParts, partialArtifact.Parts); diff != "" {
				t.Fatalf("task wrong artifact parts (+got,-want) diff = %s", diff)
			}
		})
	}
}

// newStreamedReply returns the events of an agent that streams "Hello".
func newStreamedReply() []*session.Event {
	return []*session.Event{
		{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Hel", genai.RoleModel), Partial: true}},
		{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("lo", genai.RoleModel), Partial: true}},
		{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Hello", genai.RoleModel)}},
	}
}

func TestA2ANonStreamingCallerOfStreamingAgent(t *testing.T) {
	serverB := startA2AServer(newAgentExecutor(newADKEventReplay(t, "agent-b", newStreamedReply()), nil, adka2a.OutputArtifactPerRun, false))
	defer serverB.Close()
	serverA := startA2AServer(newAgentExecutor(newA2ARemoteAgent(t, "agent-b", serverB), nil, adka2a.OutputArtifactPerRun, false))
	defer serverA.Close()

	for _, tc := range []struct {
		name   string
		server *testA2AServer
	}{
		{name: "direct", server: serverB},
		{name: "through a proxy agent", server: serverA},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ictx := newInvocationContextWithStreamingMode(t, []*session.Event{newUserHello()}, agent.StreamingModeNone)
			events, err := runAndCollect(ictx, newA2ARemoteAgent(t, "remote", tc.server))
			if err != nil {
				t.Fatalf("agent.Run() error = %v", err)
			}
			if len(events) != 1 {
				t.Fatalf("agent.Run() returned %d events, want 1", len(events))
			}
			if diff := cmp.Diff(genai.NewContentFromText("Hello", genai.RoleModel), events[0].Content); diff != "" {
				t.Errorf("agent.Run() wrong content (+got,-want):\n%s", diff)
			}
		})
	}
}

func TestA2ANonStreamingCallerKeepsDraftOfCanceledTask(t *testing.T) {
	for _, tc := range []struct {
		name  string
		draft *genai.Part
	}{
		{name: "text", draft: genai.NewPartFromText("Draft")},
		// The same content as the reset the executor writes when a run ends.
		{name: "empty data", draft: genai.NewPartFromBytes([]byte("<a2a_datapart_json>{}</a2a_datapart_json>"), "text/plain")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			testNonStreamingCallerKeepsDraft(t, tc.draft)
		})
	}
}

func testNonStreamingCallerKeepsDraft(t *testing.T, draft *genai.Part) {
	taskIDs := make(chan a2a.TaskID, 1)
	drafting := utils.Must(agent.New(agent.Config{
		Name: "drafting",
		Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				event := session.NewEvent(ic, ic.InvocationID())
				event.LLMResponse = model.LLMResponse{Content: genai.NewContentFromParts([]*genai.Part{draft}, genai.RoleModel), Partial: true}
				if yield(event, nil) {
					<-ic.Done()
				}
			}
		},
	}))
	server := startA2AServer(adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerConfig: runner.Config{AppName: "drafting", SessionService: session.InMemoryService(), Agent: drafting},
		BeforeExecuteCallback: func(ctx context.Context, execCtx *a2asrv.ExecutorContext) (context.Context, error) {
			taskIDs <- execCtx.TaskID
			return ctx, nil
		},
	}))
	defer server.Close()

	client := newA2AClient(t, server)
	var canceled a2a.TaskID
	var wg sync.WaitGroup
	defer wg.Wait()
	wg.Go(func() {
		select {
		case canceled = <-taskIDs:
		case <-t.Context().Done():
			return
		}
		// Cancel once the task holds the draft.
		for {
			task, err := client.GetTask(t.Context(), &a2a.GetTaskRequest{ID: canceled})
			if t.Context().Err() != nil {
				return
			}
			if err == nil && len(task.Artifacts) > 0 {
				break
			}
			time.Sleep(time.Millisecond)
		}
		if _, err := client.CancelTask(t.Context(), &a2a.CancelTaskRequest{ID: canceled}); err != nil {
			t.Errorf("client.CancelTask() error = %v", err)
		}
	})

	want := genai.NewContentFromParts([]*genai.Part{draft}, genai.RoleModel)
	ictx := newInvocationContextWithStreamingMode(t, []*session.Event{newUserHello()}, agent.StreamingModeNone)
	events, err := runAndCollect(ictx, newA2ARemoteAgent(t, "remote", server))
	if err != nil {
		t.Fatalf("agent.Run() error = %v", err)
	}
	if len(events) != 1 {
		t.Fatalf("agent.Run() returned %d events, want 1", len(events))
	}
	if diff := cmp.Diff(want, events[0].Content); diff != "" {
		t.Errorf("agent.Run() wrong content (+got,-want):\n%s", diff)
	}

	wg.Wait()
	task, err := client.GetTask(t.Context(), &a2a.GetTaskRequest{ID: canceled})
	if err != nil {
		t.Fatalf("client.GetTask() error = %v", err)
	}
	if task.Status.State != a2a.TaskStateCanceled {
		t.Errorf("client.GetTask() state = %q, want %q", task.Status.State, a2a.TaskStateCanceled)
	}
	event, err := adka2a.ToSessionEvent(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent: newA2ARemoteAgent(t, "remote", server),
	}), task)
	if err != nil {
		t.Fatalf("adka2a.ToSessionEvent() error = %v", err)
	}
	if diff := cmp.Diff(want, event.Content); diff != "" {
		t.Errorf("adka2a.ToSessionEvent() wrong content (+got,-want):\n%s", diff)
	}
}

func TestA2ARemoteAgentStreamingGeminiSuccess(t *testing.T) {
	// Server B with replayable LLMAgent
	llmModel := newGeminiModel(t, "gemini-2.5-flash")
	modelAgent := utils.Must(llmagent.New(llmagent.Config{
		Name:        "model-agent",
		Model:       llmModel,
		Instruction: "You are a helpful assistant.",
	}))
	executorB := newAgentExecutor(modelAgent, nil, adka2a.OutputArtifactPerEvent, false)
	serverB := startA2AServer(executorB)
	defer serverB.Close()

	// Server A with RemoteAgent
	remoteAgent := newA2ARemoteAgent(t, "remote-agent", serverB)
	serviceA := session.InMemoryService()
	executorA := newAgentExecutor(remoteAgent, serviceA, adka2a.OutputArtifactPerRun, false)
	serverA := startA2AServer(executorA)
	defer serverA.Close()

	ctx := t.Context()
	client := newA2AClient(t, serverA)
	msg := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("tell me about the capital of Poland"))
	msg.ContextID = a2a.NewContextID()

	// Make streaming request and aggregate results
	var taskID a2a.TaskID
	partialText, finalText := "", ""
	for event, err := range client.SendStreamingMessage(t.Context(), &a2a.SendMessageRequest{Message: msg}) {
		if err != nil {
			t.Fatalf("client.SendStreamingMessage() error = %v", err)
		}
		if tau, ok := event.(*a2a.TaskArtifactUpdateEvent); ok {
			if adka2a.IsPartial(tau.Metadata) && tau.LastChunk {
				if len(tau.Artifact.Parts) != 1 {
					t.Fatalf("got %d parts in final partial artifact update, want 1", len(tau.Artifact.Parts))
				}
				if dp := tau.Artifact.Parts[0]; dp.Data() == nil || len(dp.Data().(map[string]any)) > 0 {
					t.Fatalf("got %v part in final partial artifact update, want empty data part", tau.Artifact.Parts[0])
				}
				continue
			}

			if adka2a.IsPartial(tau.Metadata) {
				for _, p := range tau.Artifact.Parts {
					partialText += p.Text()
				}
				continue
			}

			if len(finalText) > 0 {
				t.Fatal("got multiple non-partial updates, want 1")
			}
			finalText = tau.Artifact.Parts[0].Text()
		}
		taskID = event.TaskInfo().TaskID
	}

	// Check streaming contents
	if len(finalText) == 0 {
		t.Fatal("got empty final text")
	}
	if diff := cmp.Diff(partialText, finalText); diff != "" {
		t.Fatalf("got final event text different from streaming (+got, -want), diff = %s", diff)
	}

	// Check A2A Task state
	task, err := client.GetTask(ctx, &a2a.GetTaskRequest{ID: taskID})
	if err != nil {
		t.Fatalf("client.GetTask() error = %v", err)
	}
	if task.Status.State != a2a.TaskStateCompleted {
		t.Fatalf("task state = %q, want %q", task.Status.State, a2a.TaskStateCompleted)
	}

	// Check Session Store state
	fullSessionResp, err := serviceA.Get(ctx, &session.GetRequest{
		AppName:   remoteAgent.Name(),
		UserID:    "A2A_USER_" + msg.ContextID,
		SessionID: msg.ContextID,
	})
	if err != nil {
		t.Fatalf("serviceA.GetSession() error = %v", err)
	}
	events := fullSessionResp.Session.Events()
	if events.Len() != 3 {
		t.Fatalf("got event count = %d, want [user-msg, response, turn-complete]", events.Len())
	}
	if events.At(0).Author != "user" {
		t.Fatalf("got first event author = %s, want user", events.At(0).Author)
	}
	if !events.At(2).TurnComplete || events.At(2).Content != nil {
		t.Fatalf("got last event turn complete = true with no content, got turn complete = %v, content = %v", events.At(2).TurnComplete, events.At(2).Content)
	}
	if len(events.At(1).Content.Parts) != 1 {
		t.Fatalf("got content event with %d parts, want 1", len(events.At(1).Content.Parts))
	}
	if diff := cmp.Diff(finalText, events.At(1).Content.Parts[0].Text); diff != "" {
		t.Fatalf("got content event text different from A2A response (+got, -want), diff = %s", diff)
	}
}

func TestA2ARemoteAgentStreamingGeminiError(t *testing.T) {
	// Server B with replayable LLMAgent which fails after emitting some events
	eventCount := 0
	const errorMessage = "connection error!"
	llmModel := newGeminiModel(t, "gemini-2.5-flash")
	modelAgent := utils.Must(llmagent.New(llmagent.Config{
		Name:        "model-agent",
		Model:       llmModel,
		Instruction: "You are a helpful assistant.",
		AfterModelCallbacks: []llmagent.AfterModelCallback{
			func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
				if eventCount < 3 {
					eventCount++
					return nil, nil
				}
				return nil, errors.New(errorMessage)
			},
		},
	}))
	executorB := newAgentExecutor(modelAgent, nil, adka2a.OutputArtifactPerRun, false)
	serverB := startA2AServer(executorB)
	defer serverB.Close()

	// Server A with RemoteAgent
	remoteAgent := newA2ARemoteAgent(t, "remote-agent", serverB)
	serviceA := session.InMemoryService()
	executorA := newAgentExecutor(remoteAgent, serviceA, adka2a.OutputArtifactPerRun, false)
	serverA := startA2AServer(executorA)
	defer serverA.Close()

	ctx := t.Context()
	client := newA2AClient(t, serverA)
	msg := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("tell me about the capital of Poland"))
	msg.ContextID = a2a.NewContextID()

	// Make streaming request and aggregate results
	var taskID a2a.TaskID
	for event, err := range client.SendStreamingMessage(t.Context(), &a2a.SendMessageRequest{Message: msg}) {
		if err != nil {
			t.Fatalf("client.SendStreamingMessage() error = %v", err)
		}
		taskID = event.TaskInfo().TaskID
	}

	// Check A2A Task state
	task, err := client.GetTask(ctx, &a2a.GetTaskRequest{ID: taskID})
	if err != nil {
		t.Fatalf("client.GetTask() error = %v", err)
	}
	if task.Status.State != a2a.TaskStateFailed {
		t.Fatalf("task state = %q, want %q", task.Status.State, a2a.TaskStateFailed)
	}
	if task.Status.Message == nil || len(task.Status.Message.Parts) != 1 {
		t.Fatalf("task status message = %v, want 1 part", task.Status.Message)
	}
	if got := task.Status.Message.Parts[0].Text(); got != "agent run failed" {
		t.Fatalf("task status message = %q, want %q", got, "agent run failed")
	}
	if len(task.Artifacts) != 1 || len(adka2a.WithoutPartialArtifacts(task.Artifacts)) != 0 {
		t.Fatalf("task artifacts = %v, want single partial artifact", task.Artifacts)
	}
	if dp := task.Artifacts[0].Parts[0]; dp.Data() == nil {
		t.Fatalf("task artifact = %v, want reset partial artifact", task.Artifacts[0])
	}

	// Check Session Store state
	fullSessionResp, err := serviceA.Get(ctx, &session.GetRequest{
		AppName:   remoteAgent.Name(),
		UserID:    "A2A_USER_" + msg.ContextID,
		SessionID: msg.ContextID,
	})
	if err != nil {
		t.Fatalf("serviceA.GetSession() error = %v", err)
	}
	events := fullSessionResp.Session.Events()
	if events.Len() != 2 {
		t.Fatalf("got event count = %d, want 2", events.Len())
	}
	if got := events.At(1).ErrorMessage; got != "agent run failed" {
		t.Fatalf("got event error message = %q, want %q", got, "agent run failed")
	}
}

type llmStub struct {
	name            string
	generateContent func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error]
}

func (d *llmStub) Name() string {
	return d.name
}

func (*llmStub) Capabilities() model.Capabilities { return model.Capabilities{} }

func (d *llmStub) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return d.generateContent(ctx, req, stream)
}

func newLongRunningTool(t *testing.T) tool.Tool {
	t.Helper()
	requestApproval, err := functiontool.New(functiontool.Config{
		Name:          approvalToolName,
		Description:   "Request approval before proceeding.",
		IsLongRunning: true,
	}, func(ctx agent.Context, x map[string]any) (approval, error) {
		return approval{Status: approvalStatusPending, TicketID: a2a.NewContextID()}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	return requestApproval
}

func newToolConfirmation(t *testing.T) tool.Tool {
	t.Helper()

	requestApproval, err := functiontool.New(functiontool.Config{
		Name:        approvalToolName,
		Description: "Request approval before proceeding.",
	}, func(ctx agent.Context, x map[string]any) (approval, error) {
		confirmation := ctx.ToolConfirmation()
		if confirmation == nil {
			ticketID := a2a.NewContextID()
			if err := ctx.RequestConfirmation("I need approval", map[string]string{"ticket_id": ticketID}); err != nil {
				return approval{}, err
			}
			return approval{Status: approvalStatusPending, TicketID: ticketID}, nil
		}
		if !confirmation.Confirmed {
			return approval{}, fmt.Errorf("confirmation was rejected")
		}
		jsonBytes, err := json.Marshal(confirmation.Payload)
		if err != nil {
			return approval{}, fmt.Errorf("error marshaling payload %s: %w", confirmation.Payload, err)
		}
		var payload approval
		if err := json.Unmarshal(jsonBytes, &payload); err != nil {
			return approval{}, fmt.Errorf("error unmarshalling payload %s: %w", confirmation.Payload, err)
		}
		return approval{Status: approvalStatusVerified, TicketID: payload.TicketID}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	return requestApproval
}

func newInputRequestingAgent(t *testing.T, name string, requestApproval tool.Tool) agent.Agent {
	t.Helper()
	return utils.Must(llmagent.New(llmagent.Config{
		Name:  name,
		Tools: []tool.Tool{requestApproval},
		Model: &llmStub{
			generateContent: func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					lastMessage := req.Contents[len(req.Contents)-1]
					approvalResult := utils.FunctionResponses(lastMessage)
					var content *genai.Content
					switch {
					case len(approvalResult) == 0: // the first model invocation - invoke a long running tool
						content = genai.NewContentFromParts([]*genai.Part{
							genai.NewPartFromText(modelTextRequiresApproval),
							genai.NewPartFromFunctionCall(approvalToolName, map[string]any{}),
						}, genai.RoleModel)
					case len(approvalResult) == 1 && approvalResult[0].Response["status"] == string(approvalStatusPending): // the tool returned a pending result
						content = genai.NewContentFromText(modelTextWaitingForApproval, genai.RoleModel)
					default: // user approval is in the session
						content = genai.NewContentFromText(modelTextTaskComplete, genai.RoleModel)
					}
					yield(&model.LLMResponse{Content: content}, nil)
				}
			},
		},
	}))
}

func newRootAgent(name string, subAgent agent.Agent) agent.Agent {
	return utils.Must(llmagent.New(llmagent.Config{
		Name:      name,
		SubAgents: []agent.Agent{subAgent},
		Model: &llmStub{
			name: name + "-model",
			generateContent: func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{
						Content: genai.NewContentFromParts([]*genai.Part{
							genai.NewPartFromText(modelTextRootTransfer),
							genai.NewPartFromFunctionCall(transferToolName, map[string]any{"agent_name": subAgent.Name()}),
						}, genai.RoleModel),
					}, nil)
				}
			},
		},
	}))
}

// failingCreateSessionService fails every session creation, so the executor
// fails before the agent runs.
type failingCreateSessionService struct {
	session.Service
}

func (failingCreateSessionService) Create(context.Context, *session.CreateRequest) (*session.CreateResponse, error) {
	return nil, errors.New("session creation failed")
}

func newAgentExecutor(agnt agent.Agent, service session.Service, mode adka2a.OutputMode, exposeErrorDetails bool) a2asrv.AgentExecutor {
	if service == nil {
		service = session.InMemoryService()
	}
	return adka2a.NewExecutor(adka2a.ExecutorConfig{
		OutputMode: mode,
		RunnerConfig: runner.Config{
			AppName:        agnt.Name(),
			SessionService: service,
			Agent:          agnt,
		},
		RunConfig:          agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		ExposeErrorDetails: exposeErrorDetails,
	})
}

func mustSendMessage(t *testing.T, client *a2aclient.Client, msg *a2a.Message) *a2a.Task {
	t.Helper()
	sendParams := &a2a.SendMessageRequest{Message: msg}
	result, err := client.SendMessage(t.Context(), sendParams)
	if err != nil {
		t.Fatalf("client.SendMessage() error = %v", err)
	}
	task, ok := result.(*a2a.Task)
	if !ok {
		t.Fatalf("client.SendMessage() result is %T, want *a2a.Task", result)
	}
	return task
}

func filterPartial(parts []*a2a.Part) []*a2a.Part {
	var result []*a2a.Part
	for _, p := range parts {
		if b, _ := p.Meta()[adka2a.ToA2AMetaKey("partial")].(bool); b {
			continue
		}
		result = append(result, p)
	}
	return result
}

func findLongRunningCall(t *testing.T, parts []*genai.Part) (*genai.FunctionCall, *genai.FunctionResponse) {
	t.Helper()
	content := genai.NewContentFromParts(parts, genai.RoleModel)
	calls := utils.FunctionCalls(content)
	responses := utils.FunctionResponses(content)
	if len(calls) > 1 {
		t.Fatalf("got %d calls, want 1", len(calls))
	}
	if len(responses) > 1 {
		t.Fatalf("got %d responses, want 1", len(responses))
	}
	var call *genai.FunctionCall
	if len(calls) == 1 {
		call = calls[0]
	}
	var response *genai.FunctionResponse
	if len(responses) == 1 {
		response = responses[0]
	}
	return call, response
}

func toA2AParts(t *testing.T, parts []*genai.Part, callIDs []string) []*a2a.Part {
	t.Helper()
	result, err := adka2a.ToA2AParts(parts, callIDs)
	if err != nil {
		t.Fatalf("adka2a.ToA2AParts() error = %v", err)
	}
	return result
}

func toGenaiParts(t *testing.T, a2aParts []*a2a.Part) []*genai.Part {
	t.Helper()
	parts, err := adka2a.ToGenAIParts(a2aParts)
	if err != nil {
		t.Fatalf("adka2a.ToGenAIParts() error = %v", err)
	}
	return parts
}

func toMap(t *testing.T, v any) map[string]any {
	t.Helper()
	result, err := converters.ToMapStructure(v)
	if err != nil {
		t.Fatalf("converters.ToMapStructure error = %v", err)
	}
	return result
}

func fromMap[T any](t *testing.T, m map[string]any) *T {
	t.Helper()
	result, err := converters.FromMapStructure[T](m)
	if err != nil {
		t.Fatalf("converters.FromMapStructure() error = %v", err)
	}
	return result
}

func newA2AClient(t *testing.T, server *testA2AServer) *a2aclient.Client {
	t.Helper()

	result, err := a2aclient.NewFromCard(t.Context(), &a2a.AgentCard{
		SupportedInterfaces: []*a2a.AgentInterface{
			a2a.NewAgentInterface(server.URL, a2a.TransportProtocolJSONRPC),
		},
		Capabilities: a2a.AgentCapabilities{Streaming: true},
	})
	if err != nil {
		t.Fatalf("a2aclient.NewFromEndpoints() error = %v", err)
	}
	return result
}

func createLongRunningToolApproval(t *testing.T, pendingResponse *genai.FunctionResponse) *genai.Part {
	t.Helper()
	pendingApproval := fromMap[approval](t, pendingResponse.Response)
	response := genai.NewPartFromFunctionResponse(approvalToolName, toMap(t, approval{
		Status:   approvalStatusApproved,
		TicketID: pendingApproval.TicketID,
	}))
	response.FunctionResponse.ID = pendingResponse.ID
	return response
}

func createToolConfirmationApproval(t *testing.T, toolCall *genai.FunctionCall) *genai.Part {
	t.Helper()
	tcMap, ok := toolCall.Args["toolConfirmation"].(map[string]any)
	if !ok {
		t.Fatalf("toolCall = %v, want toolConfirmation", toolCall)
	}
	payloadMap, ok := tcMap["payload"].(map[string]any)
	if !ok {
		t.Fatalf("toolCall = %v, want payload", toolCall)
	}
	ticketID, ok := payloadMap["ticket_id"].(string)
	if !ok {
		t.Fatalf("toolCall = %v, want ticket_id", toolCall)
	}
	return &genai.Part{
		FunctionResponse: &genai.FunctionResponse{
			ID:   toolCall.ID,
			Name: toolCall.Name,
			Response: map[string]any{
				"confirmed": true,
				"payload":   map[string]string{"ticket_id": ticketID},
			},
		},
	}
}

func newGeminiTestClientConfig(t *testing.T, rrfile string) (http.RoundTripper, bool) {
	t.Helper()
	rr, err := testutil.NewGeminiTransport(rrfile)
	if err != nil {
		t.Fatal(err)
	}

	// Ensure the transport is closed to flush data and release locks
	if c, ok := rr.(io.Closer); ok {
		t.Cleanup(func() {
			if err := c.Close(); err != nil {
				t.Errorf("failed to close transport: %v", err)
			}
		})
	}

	recording, _ := httprr.Recording(rrfile)
	return rr, recording
}

func newGeminiModel(t *testing.T, modelName string) model.LLM {
	apiKey := "fakeKey"
	trace := filepath.Join("testdata", strings.ReplaceAll(t.Name()+".httprr", "/", "_"))
	transport, recording := newGeminiTestClientConfig(t, trace)
	if recording { // if we are recording httprr trace, don't use the fakeKey.
		apiKey = ""
	}

	model, err := gemini.NewModel(t.Context(), modelName, &genai.ClientConfig{
		HTTPClient: &http.Client{Transport: transport},
		APIKey:     apiKey,
	})
	if err != nil {
		t.Fatalf("failed to create model: %v", err)
	}
	return model
}

func TestA2AMultiHopInputRequiredCancellation(t *testing.T) {
	remoteAgentName := "remote-agent-B"
	remoteTaskIDChan := make(chan a2a.TaskID, 1)
	serverB := startA2AServer(&mockA2AExecutor{
		executeFn: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
			return func(yield func(a2a.Event, error) bool) {
				remoteTaskIDChan <- reqCtx.TaskID
				if !yield(a2a.NewSubmittedTask(reqCtx, reqCtx.Message), nil) {
					return
				}
				ev := a2a.NewStatusUpdateEvent(reqCtx, a2a.TaskStateInputRequired, a2a.NewMessage(a2a.MessageRoleAgent, &a2a.Part{
					Content:  a2a.Data{Value: map[string]any{"id": "call-1", "name": "foo"}},
					Metadata: map[string]any{"adk_is_long_running": true, "adk_type": "function_call"},
				}))
				yield(ev, nil)
			}
		},
		cancelFn: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
			return func(yield func(a2a.Event, error) bool) {
				yield(a2a.NewStatusUpdateEvent(reqCtx, a2a.TaskStateCanceled, nil), nil)
			}
		},
	})
	defer serverB.Close()

	// Server A
	remoteAgent := newA2ARemoteAgent(t, remoteAgentName, serverB)
	rootAgent := newRootAgent("root", remoteAgent)
	executorA := newAgentExecutor(rootAgent, nil, adka2a.OutputArtifactPerRun, false)
	serverA := startA2AServer(executorA)
	defer serverA.Close()

	// Send message
	clientA := newA2AClient(t, serverA)
	msg1 := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Hello"))
	task1 := mustSendMessage(t, clientA, msg1)
	if task1.Status.State != a2a.TaskStateInputRequired {
		t.Fatalf("task1.Status.State = %q, want %q", task1.Status.State, a2a.TaskStateInputRequired)
	}

	// Cancel the task on Server A.
	_, err := clientA.CancelTask(t.Context(), &a2a.CancelTaskRequest{ID: task1.ID})
	// TODO(wolo): remove this temporary retry once a2a-go fixes the race
	// between input-required delivery and unregistering the execution
	// (https://github.com/a2aproject/a2a-go/pull/588).
	if errors.Is(err, a2a.ErrTaskNotCancelable) {
		_, err = clientA.CancelTask(t.Context(), &a2a.CancelTaskRequest{ID: task1.ID})
	}
	if err != nil {
		t.Fatalf("client.CancelTask() error = %v", err)
	}

	// Verify that Server B's task was canceled
	remoteTaskID := <-remoteTaskIDChan
	clientB := newA2AClient(t, serverB)
	remoteTask, err := clientB.GetTask(t.Context(), &a2a.GetTaskRequest{ID: remoteTaskID})
	if err != nil {
		t.Fatalf("client.CancelTask() error = %v", err)
	}
	if remoteTask.Status.State != a2a.TaskStateCanceled {
		t.Fatalf("remoteTask.Status.State = %q, want %q", remoteTask.Status.State, a2a.TaskStateCanceled)
	}
}

func TestA2AMultiHopStructuredErrorPropagation(t *testing.T) {
	// Server B with structured error serialization logic
	structuredErr := a2a.NewDataPart(map[string]any{"error_type": "auth_required"})
	serverB := startA2AServer(adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerConfig: runner.Config{
			AppName: "broken",
			Agent: utils.Must(agent.New(agent.Config{
				Name: "broken",
				Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						yield(nil, a2a.ErrUnauthorized)
					}
				},
			})),
			SessionService: session.InMemoryService(),
		},
		AfterExecuteCallback: func(ctx adka2a.ExecutorContext, finalEvent *a2a.TaskStatusUpdateEvent, err error) error {
			if errors.Is(err, a2a.ErrUnauthorized) {
				finalEvent.Status.Message.Parts = append(finalEvent.Status.Message.Parts, structuredErr)
			}
			return nil
		},
	}))
	defer serverB.Close()

	// Server A, default configuration
	remoteAgent := newA2ARemoteAgent(t, "broken-remote", serverB)
	rootAgent := newRootAgent("root", remoteAgent)
	executorA := newAgentExecutor(rootAgent, nil, adka2a.OutputArtifactPerRun, false)
	serverA := startA2AServer(executorA)
	defer serverA.Close()

	// Send message
	clientA := newA2AClient(t, serverA)
	msg1 := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Hello"))
	task1 := mustSendMessage(t, clientA, msg1)
	if task1.Status.State != a2a.TaskStateFailed {
		t.Fatalf("task1.Status.State = %q, want %q", task1.Status.State, a2a.TaskStateFailed)
	}
	if len(task1.Status.Message.Parts) != 2 {
		t.Fatalf("len(task1.Status.Message.Parts) = %d, want len([error text, extra parts]) = 2", len(task1.Status.Message.Parts))
	}
	if got := task1.Status.Message.Parts[0].Text(); got != "agent run failed" {
		t.Fatalf("status.Message.Parts[0].Text() = %q, want %q", got, "agent run failed")
	}
	if diff := cmp.Diff(task1.Status.Message.Parts[1].Data(), structuredErr.Data()); diff != "" {
		t.Fatalf("wrong structured error part (-want,+got):\n%s", diff)
	}
}

func newPlainFailedA2AExecutor(parts ...*a2a.Part) *mockA2AExecutor {
	return &mockA2AExecutor{
		executeFn: func(_ context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
			return func(yield func(a2a.Event, error) bool) {
				if execCtx.StoredTask == nil {
					if !yield(a2a.NewSubmittedTask(execCtx, execCtx.Message), nil) {
						return
					}
				}
				yield(a2a.NewStatusUpdateEvent(execCtx, a2a.TaskStateFailed, a2a.NewMessage(a2a.MessageRoleAgent, parts...)), nil)
			}
		},
	}
}

func assertTaskOmitsStrings(t *testing.T, task *a2a.Task, forbidden ...string) {
	t.Helper()
	rawTask, err := json.Marshal(task)
	if err != nil {
		t.Fatalf("json.Marshal(task) error = %v", err)
	}
	payload := string(rawTask)
	for _, needle := range forbidden {
		if strings.Contains(payload, needle) {
			t.Fatalf("serialized task leaked %q: %s", needle, payload)
		}
	}
}

func TestA2ARemoteAgentEdgeRedactsDownstreamErrors(t *testing.T) {
	t.Run("downstream ADK server with ExposeErrorDetails=true behind edge ExposeErrorDetails=false", func(t *testing.T) {
		brokenAgent := utils.Must(agent.New(agent.Config{
			Name: "downstream",
			Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					yield(nil, errors.New("connection error!"))
				}
			},
		}))
		executorB := newAgentExecutor(brokenAgent, nil, adka2a.OutputArtifactPerRun, true)
		serverB := startA2AServer(executorB)
		defer serverB.Close()

		remoteAgent := newA2ARemoteAgent(t, "downstream-remote", serverB)
		rootAgent := newRootAgent("edge", remoteAgent)
		executorA := newAgentExecutor(rootAgent, nil, adka2a.OutputArtifactPerRun, false)
		serverA := startA2AServer(executorA)
		defer serverA.Close()

		clientA := newA2AClient(t, serverA)
		task := mustSendMessage(t, clientA, a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Hello")))
		if task.Status.State != a2a.TaskStateFailed {
			t.Fatalf("task.Status.State = %q, want %q", task.Status.State, a2a.TaskStateFailed)
		}
		if task.Status.Message == nil || len(task.Status.Message.Parts) != 1 {
			t.Fatalf("task.Status.Message = %v, want 1 part", task.Status.Message)
		}
		if got := task.Status.Message.Parts[0].Text(); got != "agent run failed" {
			t.Fatalf("status.Message.Parts[0].Text() = %q, want %q", got, "agent run failed")
		}
		assertTaskOmitsStrings(t, task, "connection error!")
	})

	t.Run("third-party A2A peer failed message without adk_is_error_message is redacted", func(t *testing.T) {
		serverB := startA2AServer(newPlainFailedA2AExecutor(
			a2a.NewTextPart("query failed"),
			a2a.NewTextPart("postgres://user:pass@10.0.0.5:5432 failed"),
		))
		defer serverB.Close()

		remoteAgent := newA2ARemoteAgent(t, "third-party-remote", serverB)
		executorA := newAgentExecutor(remoteAgent, nil, adka2a.OutputArtifactPerRun, false)
		serverA := startA2AServer(executorA)
		defer serverA.Close()

		clientA := newA2AClient(t, serverA)
		task := mustSendMessage(t, clientA, a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Hello")))
		if task.Status.State != a2a.TaskStateFailed {
			t.Fatalf("task.Status.State = %q, want %q", task.Status.State, a2a.TaskStateFailed)
		}
		if task.Status.Message == nil || len(task.Status.Message.Parts) != 1 {
			t.Fatalf("task.Status.Message = %v, want 1 part", task.Status.Message)
		}
		if got := task.Status.Message.Parts[0].Text(); got != "agent run failed" {
			t.Fatalf("status.Message.Parts[0].Text() = %q, want %q", got, "agent run failed")
		}
		if len(task.Artifacts) != 0 {
			t.Fatalf("task.Artifacts = %v, want empty", task.Artifacts)
		}
		assertTaskOmitsStrings(t, task, "query failed", "postgres://")
	})

	t.Run("3-hop edge(false) -> intermediate(true) -> third-party multi-part failure is redacted", func(t *testing.T) {
		serverC := startA2AServer(newPlainFailedA2AExecutor(
			a2a.NewTextPart("query failed"),
			a2a.NewTextPart("postgres://user:pass@10.0.0.5:5432 failed"),
		))
		defer serverC.Close()

		remoteC := newA2ARemoteAgent(t, "third-party-c", serverC)
		executorB := newAgentExecutor(remoteC, nil, adka2a.OutputArtifactPerRun, true)
		serverB := startA2AServer(executorB)
		defer serverB.Close()

		remoteB := newA2ARemoteAgent(t, "intermediate-b", serverB)
		rootAgent := newRootAgent("edge", remoteB)
		executorA := newAgentExecutor(rootAgent, nil, adka2a.OutputArtifactPerRun, false)
		serverA := startA2AServer(executorA)
		defer serverA.Close()

		clientA := newA2AClient(t, serverA)
		task := mustSendMessage(t, clientA, a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Hello")))
		if task.Status.State != a2a.TaskStateFailed {
			t.Fatalf("task.Status.State = %q, want %q", task.Status.State, a2a.TaskStateFailed)
		}
		if task.Status.Message == nil || len(task.Status.Message.Parts) != 1 {
			t.Fatalf("task.Status.Message = %v, want 1 part", task.Status.Message)
		}
		if got := task.Status.Message.Parts[0].Text(); got != "agent run failed" {
			t.Fatalf("status.Message.Parts[0].Text() = %q, want %q", got, "agent run failed")
		}
		assertTaskOmitsStrings(t, task, "query failed", "postgres://")
	})
}
