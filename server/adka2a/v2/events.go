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
	"fmt"
	"maps"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/a2ainternal"
	"google.golang.org/adk/v2/session"
)

// NewRemoteAgentEvent create a new Event authored by the agent running in the provided invocation context.
func NewRemoteAgentEvent(ctx agent.InvocationContext) *session.Event {
	event := session.NewEvent(ctx, ctx.InvocationID())
	event.Author = ctx.Agent().Name()
	event.Branch = ctx.Branch()
	return event
}

// EventToMessage converts the provided session event to A2A message.
func EventToMessage(event *session.Event) (*a2a.Message, error) {
	if event == nil {
		return nil, nil
	}
	var eventParts []*genai.Part
	if event.Content != nil {
		eventParts = event.Content.Parts
	}
	parts, err := ToA2AParts(eventParts, event.LongRunningToolIDs)
	if err != nil {
		return nil, fmt.Errorf("part conversion failed: %w", err)
	}
	eventMeta, err := toEventMeta(invocationMeta{}, event)
	if err != nil {
		return nil, fmt.Errorf("event metadata conversion failed: %w", err)
	}

	var role a2a.MessageRole
	if event.Author == "user" {
		role = a2a.MessageRoleUser
	} else {
		role = a2a.MessageRoleAgent
	}

	msg := a2a.NewMessage(role, parts...)
	msg.Metadata = setActionsMeta(msg.Metadata, event.Actions)
	if len(eventMeta) > 0 {
		if msg.Metadata == nil {
			msg.Metadata = maps.Clone(eventMeta)
		} else {
			maps.Copy(msg.Metadata, eventMeta)
		}
	}
	return msg, nil
}

// ToSessionEvent converts the provided a2a event to session event authored by the agent running in the provided invocation context.
// File URIs go through the default [google.golang.org/adk/v2/server/fileuri.Policy], which denies them unless the
// ADK_ALLOW_ALL_FILE_URIS environment variable is "1" or "true".
// Peer adk_escalate metadata is copied into Actions.Escalate, which can
// trigger control-flow actions in enclosing agents, such as ending loops or
// parallel execution early, or propagate upstream. Clear Actions.Escalate or
// set DisallowEscalate on remoteagent.A2AConfig for untrusted peers.
func ToSessionEvent(ctx agent.InvocationContext, event a2a.Event) (*session.Event, error) {
	return ToSessionEventWithParts(ctx, event, nil)
}

// ToSessionEventWithParts converts the provided a2a event to session event with custom part converter.
// With a nil partConverter, file URIs go through the default [google.golang.org/adk/v2/server/fileuri.Policy].
// Peer adk_escalate metadata is copied into Actions.Escalate; see [ToSessionEvent].
func ToSessionEventWithParts(ctx agent.InvocationContext, event a2a.Event, partConverter A2APartConverter) (*session.Event, error) {
	if partConverter == nil {
		partConverter = func(ctx context.Context, a2aEvent a2a.Event, part *a2a.Part) (*genai.Part, error) {
			return ToGenAIPartWithPolicy(ctx, part, nil)
		}
	}
	switch v := event.(type) {
	case *a2a.Task:
		return taskToEvent(ctx, v, partConverter)

	case *a2a.Message:
		return messageToEvent(ctx, v, partConverter)

	case *a2a.TaskArtifactUpdateEvent:
		if v.Artifact == nil || len(v.Artifact.Parts) == 0 {
			return nil, nil
		}
		if IsPartial(v.Metadata) && v.LastChunk {
			// Partial ADK artifact reset
			return nil, nil
		}
		event, err := artifactUpdateEventToEvent(ctx, v, partConverter)
		if err != nil {
			return nil, fmt.Errorf("artifact update event conversion failed: %w", err)
		}
		if len(event.Content.Parts) == 0 {
			return nil, nil
		}
		if err := processA2AMeta(v, event); err != nil {
			return nil, fmt.Errorf("metadata processing failed: %w", err)
		}
		markRelayedFailure(ctx, event, event.Content.Parts, nil)
		if partial, ok := v.Metadata[metadataPartialKey].(bool); ok {
			event.Partial = partial
		} else {
			// append=false, lastChunk=false: emitted as partial, caller restarts aggregation
			// append=false, lastChunk=true: emitted as non partial, caller drops aggregation
			// append=true, lastChunk=false: emitted as partial, caller updates aggregation
			// append=true, lastChunk=true: emitted as partial, caller updates and emits aggregation as non-partial
			event.Partial = v.Append || !v.LastChunk
		}
		return event, nil

	case *a2a.TaskStatusUpdateEvent:
		if v.Status.State.Terminal() || v.Status.State == a2a.TaskStateInputRequired {
			return finalTaskStatusUpdateToEvent(ctx, v, partConverter)
		}
		if v.Status.Message == nil {
			return nil, nil
		}
		event, err := messageToEvent(ctx, v.Status.Message, partConverter)
		if err != nil {
			return nil, fmt.Errorf("custom metadata conversion failed: %w", err)
		}
		if event == nil {
			return nil, nil
		}
		event.TurnComplete = false
		if event.Content == nil || len(event.Content.Parts) == 0 {
			return nil, nil
		}
		if err := processA2AMeta(v, event); err != nil {
			return nil, fmt.Errorf("metadata processing failed: %w", err)
		}
		// Status text is not ordinary output when the update represents a failure.
		if a2ainternal.FailureFor(ctx, event) == nil {
			markRelayedFailure(ctx, event, nil, nil)
		}
		for _, p := range event.Content.Parts {
			if p.Text != "" {
				p.Thought = true
			}
		}
		event.Partial = true
		return event, nil

	default:
		return nil, fmt.Errorf("unknown event type: %T", v)
	}
}

// ToCustomMetadata creates a session event custom metadata with A2A task and context IDs in it.
func ToCustomMetadata(taskID a2a.TaskID, ctxID string) map[string]any {
	if taskID == "" && ctxID == "" {
		return nil
	}
	result := make(map[string]any)
	if taskID != "" {
		result[customMetaTaskIDKey] = string(taskID)
	}
	if ctxID != "" {
		result[customMetaContextIDKey] = ctxID
	}
	return result
}

// GetA2ATaskInfo returns A2A task and context IDs if they are present in session event custom metadata.
func GetA2ATaskInfo(event *session.Event) (a2a.TaskID, string) {
	var taskID a2a.TaskID
	var contextID string
	if event == nil || event.CustomMetadata == nil {
		return taskID, contextID
	}
	if tid, ok := event.CustomMetadata[customMetaTaskIDKey].(string); ok {
		taskID = a2a.TaskID(tid)
	}
	if ctxID, ok := event.CustomMetadata[customMetaContextIDKey].(string); ok {
		contextID = ctxID
	}
	return taskID, contextID
}

func messageToEvent(ctx agent.InvocationContext, msg *a2a.Message, partConverter A2APartConverter) (*session.Event, error) {
	if ctx == nil {
		return nil, fmt.Errorf("InvocationContext not provided")
	}
	if msg == nil {
		return nil, nil
	}

	converted, err := convertParts(ctx, msg, msg.Parts, partConverter)
	if err != nil {
		return nil, fmt.Errorf("failed to convert message part: %w", err)
	}
	event := NewRemoteAgentEvent(ctx)
	if parts := filterNilParts(converted); len(parts) > 0 {
		event.Content = genai.NewContentFromParts(parts, toGenAIRole(msg.Role))
	}
	if err := processA2AMeta(msg, event); err != nil {
		return nil, fmt.Errorf("metadata processing failed: %w", err)
	}
	if hasFailure(event) {
		markRelayedFailure(ctx, event, nil, structuredStatusParts(msg.Parts, converted))
	}
	event.TurnComplete = true
	return event, nil
}

func artifactUpdateEventToEvent(ctx agent.InvocationContext, update *a2a.TaskArtifactUpdateEvent, partConverter A2APartConverter) (*session.Event, error) {
	if ctx == nil {
		return nil, fmt.Errorf("InvocationContext not provided")
	}
	if update == nil || update.Artifact == nil {
		return nil, nil
	}

	allParts, err := convertParts(ctx, update, update.Artifact.Parts, partConverter)
	if err != nil {
		return nil, fmt.Errorf("failed to convert artifact parts: %w", err)
	}

	event := NewRemoteAgentEvent(ctx)
	event.Content = genai.NewContentFromParts(filterNilParts(allParts), genai.RoleModel)
	event.LongRunningToolIDs = getLongRunningToolIDs(update.Artifact.Parts, allParts)
	return event, nil
}

func taskToEvent(ctx agent.InvocationContext, task *a2a.Task, partConverter A2APartConverter) (*session.Event, error) {
	if ctx == nil {
		return nil, fmt.Errorf("InvocationContext not provided")
	}

	var parts []*genai.Part
	var longRunningToolIDs []string
	for _, artifact := range task.Artifacts {
		if artifact == nil {
			continue
		}
		allParts, err := convertParts(ctx, task, artifact.Parts, partConverter)
		if err != nil {
			return nil, fmt.Errorf("failed to convert artifact parts: %w", err)
		}

		lrtIDs := getLongRunningToolIDs(artifact.Parts, allParts)

		parts = append(parts, filterNilParts(allParts)...)
		longRunningToolIDs = append(longRunningToolIDs, lrtIDs...)
	}

	event := NewRemoteAgentEvent(ctx)

	convertedStatusMsg, err := convertStatusMessage(ctx, task, task.Status, partConverter)
	if err != nil {
		return nil, err
	}
	artifactParts := parts
	parts = append(parts, convertedStatusMsg.parts...)
	longRunningToolIDs = append(longRunningToolIDs, convertedStatusMsg.longRunningToolIDs...)

	if task.Status.State == a2a.TaskStateFailed {
		if convertedStatusMsg.errorMessage != "" {
			event.ErrorMessage = convertedStatusMsg.errorMessage
		} else {
			event.ErrorMessage = "a2a task failed"
		}
	}

	isTerminal := task.Status.State.Terminal() || task.Status.State == a2a.TaskStateInputRequired
	if len(parts) == 0 && !isTerminal {
		return nil, nil
	}
	if len(parts) > 0 {
		event.Content = genai.NewContentFromParts(parts, genai.RoleModel)
	}
	if task.Status.State == a2a.TaskStateInputRequired {
		event.LongRunningToolIDs = longRunningToolIDs
	}
	if err := processA2AMeta(task, event); err != nil {
		return nil, fmt.Errorf("metadata processing failed: %w", err)
	}
	markRelayedFailure(ctx, event, artifactParts, convertedStatusMsg.structuredParts)
	// A completed, failed or canceled task is the remote agent's final response,
	// even when its artifacts replay the peer's tool calls, as an ADK peer's do.
	// Those function call and response parts would otherwise make
	// IsFinalResponse report false. These are the three states adk-python's
	// convert_a2a_task_to_event checks (to_adk_event.py). a2a-go also treats
	// rejected as terminal, but it is left out here to match Python, so this is
	// not task.Status.State.Terminal().
	switch task.Status.State {
	case a2a.TaskStateCompleted, a2a.TaskStateFailed, a2a.TaskStateCanceled:
		if len(parts) > 0 {
			event.Actions.SkipSummarization = true
		}
	}
	event.TurnComplete = isTerminal
	return event, nil
}

func finalTaskStatusUpdateToEvent(ctx agent.InvocationContext, update *a2a.TaskStatusUpdateEvent, partConverter A2APartConverter) (*session.Event, error) {
	if update == nil {
		return nil, nil
	}

	event := NewRemoteAgentEvent(ctx)

	convertedStatusMsg, err := convertStatusMessage(ctx, update, update.Status, partConverter)
	if err != nil {
		return nil, err
	}
	if len(convertedStatusMsg.parts) > 0 {
		event.Content = genai.NewContentFromParts(convertedStatusMsg.parts, genai.RoleModel)
	}
	event.LongRunningToolIDs = convertedStatusMsg.longRunningToolIDs

	if update.Status.State == a2a.TaskStateFailed {
		if convertedStatusMsg.errorMessage != "" {
			event.ErrorMessage = convertedStatusMsg.errorMessage
		} else {
			event.ErrorMessage = "a2a task failed"
		}
	}

	if err := processA2AMeta(update, event); err != nil {
		return nil, fmt.Errorf("metadata processing failed: %w", err)
	}
	markRelayedFailure(ctx, event, nil, convertedStatusMsg.structuredParts)
	event.TurnComplete = true
	return event, nil
}

func getLongRunningToolIDs(parts []*a2a.Part, converted []*genai.Part) []string {
	var ids []string
	for i, part := range parts {
		if part.Data() == nil {
			continue
		}
		if longRunning, ok := part.Meta()[a2aDataPartMetaLongRunningKey].(bool); ok && longRunning {
			if i >= len(converted) || converted[i] == nil {
				continue
			}
			fnCall := converted[i]
			if fnCall.FunctionCall == nil {
				// TODO(yarolegovich): log a warning
				continue
			}
			ids = append(ids, fnCall.FunctionCall.ID)
		}
	}
	return ids
}

func toGenAIRole(role a2a.MessageRole) genai.Role {
	if role == a2a.MessageRoleUser {
		return genai.RoleUser
	} else {
		return genai.RoleModel
	}
}

func toEventActions(meta map[string]any) session.EventActions {
	if meta == nil {
		return session.EventActions{}
	}
	var result session.EventActions
	result.Escalate, _ = meta[metadataEscalateKey].(bool)
	// TransferToAgent intentionally NOT restored from peer metadata.
	return result
}

// convertParts converts A2A parts to GenAI parts using the provided converter.
// The returned slice preserves index alignment with the input: parts for which
// the converter returns nil are kept as nil entries. Use filterNilParts to get a
// dense slice suitable for content creation.
func convertParts(ctx agent.InvocationContext, event a2a.Event, parts []*a2a.Part, partConverter A2APartConverter) ([]*genai.Part, error) {
	genaiParts := make([]*genai.Part, len(parts))
	for i, part := range parts {
		genaiPart, err := partConverter(ctx, event, part)
		if err != nil {
			return nil, fmt.Errorf("failed to convert part: %w", err)
		}
		genaiParts[i] = genaiPart
	}
	return genaiParts, nil
}

func filterNilParts(parts []*genai.Part) []*genai.Part {
	var result []*genai.Part
	for _, p := range parts {
		if p != nil {
			result = append(result, p)
		}
	}
	return result
}

type convertedStatusMessage struct {
	errorMessage       string
	parts              []*genai.Part
	structuredParts    []*genai.Part
	longRunningToolIDs []string
}

func convertStatusMessage(ctx agent.InvocationContext, event a2a.Event, status a2a.TaskStatus, partConverter A2APartConverter) (*convertedStatusMessage, error) {
	if status.Message == nil {
		return &convertedStatusMessage{}, nil
	}
	errMessage := ""
	parts := status.Message.Parts
	if status.State == a2a.TaskStateFailed && len(parts) > 0 && parts[0].Text() != "" {
		errMessage = parts[0].Text()

		isErrMessage, _ := parts[0].Metadata[metadataIsErrMessageKey].(bool)
		if isErrMessage {
			parts = parts[1:]
		}
	}

	convertedParts, err := convertParts(ctx, event, parts, partConverter)
	if err != nil {
		return nil, fmt.Errorf("failed to convert status message parts: %w", err)
	}
	var structured []*genai.Part
	code, _ := event.Meta()[metadataErrorCodeKey].(string)
	if status.State == a2a.TaskStateFailed || code != "" {
		structured = structuredStatusParts(parts, convertedParts)
	}
	return &convertedStatusMessage{
		errorMessage:       errMessage,
		structuredParts:    structured,
		parts:              filterNilParts(convertedParts),
		longRunningToolIDs: getLongRunningToolIDs(parts, convertedParts),
	}, nil
}

func hasFailure(event *session.Event) bool {
	return event.ErrorCode != "" || event.ErrorMessage != ""
}

func structuredStatusParts(source []*a2a.Part, converted []*genai.Part) []*genai.Part {
	var result []*genai.Part
	for i, part := range source {
		if part.Data() != nil && converted[i] != nil && converted[i].Text == "" {
			result = append(result, converted[i])
		}
	}
	return result
}

func markRelayedFailure(ctx context.Context, event *session.Event, artifactParts, structuredParts []*genai.Part) {
	if !hasFailure(event) {
		return
	}
	provenance := &a2ainternal.Failure{}
	if len(artifactParts) > 0 {
		provenance.ArtifactParts = make(map[*genai.Part]bool, len(artifactParts))
		for _, part := range artifactParts {
			provenance.ArtifactParts[part] = true
		}
	}
	if len(structuredParts) > 0 {
		provenance.StructuredParts = make(map[*genai.Part]bool, len(structuredParts))
		for _, part := range structuredParts {
			provenance.StructuredParts[part] = true
		}
	}
	a2ainternal.TrackFailure(ctx, event, provenance)
}
