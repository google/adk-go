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
	"fmt"
	"maps"
	"slices"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/uuid"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

// NewRemoteAgentEvent create a new Event authored by the agent running in the provided invocation context.
func NewRemoteAgentEvent(ctx agent.InvocationContext) *session.Event {
	event := session.NewEvent(ctx, ctx.InvocationID())
	event.Author = ctx.Agent().Name()
	event.Branch = ctx.Branch()
	return event
}

// peerEventAuthor is the author of a converted event when no invocation context is given.
const peerEventAuthor = "a2a agent"

// newPeerEvent returns NewRemoteAgentEvent(ctx), or for a nil ctx an event authored by
// peerEventAuthor with a fresh invocation id and no branch.
func newPeerEvent(ctx agent.InvocationContext) *session.Event {
	if ctx != nil {
		return NewRemoteAgentEvent(ctx)
	}
	bg := context.Background()
	event := session.NewEvent(bg, platform.NewUUID(bg))
	event.Author = peerEventAuthor
	return event
}

// converterContext returns the context a part converter receives: ctx, or
// context.Background() when ctx is nil.
func converterContext(ctx agent.InvocationContext) context.Context {
	if ctx == nil {
		return context.Background()
	}
	return ctx
}

// EventToMessage converts the provided session event to A2A message.
// Custom metadata keys that ADK reserves for itself (prefix "__adk_internal_")
// are not written to the message metadata, and adk_custom_metadata is left out
// when no key remains.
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

// ToSessionEvent converts the provided A2A event to a session event. It is
// [ToSessionEventWithParts] with the default part converter, [ToGenAIPart].
func ToSessionEvent(ctx agent.InvocationContext, event a2a.Event) (*session.Event, error) {
	return ToSessionEventWithParts(ctx, event, nil)
}

// ToSessionEventWithParts converts an A2A task, message, task status update or
// task artifact update received from a remote A2A peer to a session event.
//
// ctx may be nil. The event is authored by ctx's agent with ctx's invocation
// id and branch; for a nil ctx it is authored by "a2a agent" with a fresh
// invocation id and no branch. ctx must not be a typed nil.
//
// When event is a *a2a.TaskArtifactUpdateEvent that produces a non-nil event
// and ctx is non-nil with non-empty ctx.InvocationID() and event.Artifact.ID,
// the returned event's ID is deterministically derived from the invocation ID
// and artifact ID (bypassing any [platform.UUIDProvider] on ctx) so every chunk
// of one artifact within an invocation shares one event ID, while updates for
// different artifacts or invocations receive distinct IDs. When ctx is nil,
// ctx.InvocationID() is empty, or event.Artifact.ID is empty, and for all other
// A2A event types, the event keeps a freshly generated ID from [platform.NewUUID].
//
// partConverter may be nil, meaning [ToGenAIPart]. It is called once per A2A
// part used, in order, with ctx (or [context.Background] when ctx is nil) and
// the A2A event being converted. The parts of a result replace the A2A part in
// order; a nil or empty result drops the part. An error fails the conversion,
// and so does a result that holds a nil part, with an error such as "convert
// message: part <i>: part converter returned a nil part at index <j>" ("convert
// task", "convert status update" or "convert artifact update" for the other
// inputs), where i is the index of the A2A part and j the index in the result.
// The ids of every function call among the parts converted from a part whose
// metadata adk_is_long_running is true become the event's LongRunningToolIDs,
// in every task state.
//
// The parts of a task are its artifact parts, followed by the parts of its
// status message when the state is input-required or auth-required, or when the
// artifacts have no parts and the state ends the interaction (completed,
// failed, canceled, rejected). In every other case the status message
// contributes no part and no action. A task or status update that is
// input-required or auth-required, has no long-running id, and has a text or a
// data part among the parts it converted, a task's artifact parts included, gets
// a function call named mock_function_call_for_required_user_input or
// mock_function_call_for_required_user_auth in place of the last such part, and
// that call's id as its only long-running id.
//
// From the metadata the peer sends with a message, an artifact or a status
// message, the event gets only two actions, Escalate and SkipSummarization
// (adk_actions, or the flat adk_escalate key when adk_actions is absent), and
// the grounding, usage, citation and custom metadata and the error code. A
// metadata value may be a map or a JSON string of a map; an invalid value is
// dropped. Custom metadata keys that ADK reserves for itself (prefix
// "__adk_internal_") are never restored, and the A2A task and context ids are
// always added to the custom metadata. The metadata of the task or update
// itself, which adk-go's executor writes, is read last: it sets each of the two
// actions that the other sources leave unset, and gives the GenAI fields and
// custom metadata only when no other source yields any of them. For an artifact
// update, the other source is its artifact, so the artifact's escalate wins
// over the update's and the update's skip summarization still applies when the
// artifact does not set it. The task's or update's own metadata never makes an
// event by itself. TransferToAgent is never restored; see
// [TransferToAgentFromMeta].
//
// The result is (nil, nil) when the A2A event yields nothing to record: no
// content, no action, and either a state that does not end the interaction or
// parts that the converter dropped. An event without content is returned for a
// task or status update without parts whose state ends or pauses the
// interaction (completed, failed, canceled, rejected, input-required,
// auth-required), and for a message without parts whose metadata carries an
// action. A message without parts and without an action gives (nil, nil). A nil
// event, a typed nil, or an artifact
// update without an artifact returns an error. The input and its metadata maps
// are never modified, and the result never shares maps with them.
func ToSessionEventWithParts(ctx agent.InvocationContext, event a2a.Event, partConverter A2APartConverter) (*session.Event, error) {
	if partConverter == nil {
		partConverter = func(ctx context.Context, a2aEvent a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
			return converters.Single(ToGenAIPart(part))
		}
	}
	switch v := event.(type) {
	case nil:
		return nil, errors.New("a2a event is nil")
	case *a2a.Task:
		if v == nil {
			return nil, errors.New("a2a task is nil")
		}
		return taskToEvent(ctx, v, partConverter)
	case *a2a.Message:
		if v == nil {
			return nil, errors.New("a2a message is nil")
		}
		return messageToEvent(ctx, v, partConverter)
	case *a2a.TaskArtifactUpdateEvent:
		if v == nil {
			return nil, errors.New("a2a artifact update is nil")
		}
		if v.Artifact == nil {
			return nil, errors.New("a2a artifact update has no artifact")
		}
		return artifactUpdateToEvent(ctx, v, partConverter)
	case *a2a.TaskStatusUpdateEvent:
		if v == nil {
			return nil, errors.New("a2a status update is nil")
		}
		return statusUpdateToEvent(ctx, v, partConverter)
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

// convertedParts is the result of converting a list of A2A parts.
type convertedParts struct {
	parts []*genai.Part
	// longRunning holds function call ids in first-seen order, without duplicates.
	longRunning []string
}

func (c convertedParts) append(other convertedParts) convertedParts {
	c.parts = append(c.parts, other.parts...)
	for _, id := range other.longRunning {
		if !slices.Contains(c.longRunning, id) {
			c.longRunning = append(c.longRunning, id)
		}
	}
	return c
}

// convertA2AParts converts parts in order with conv. The parts of a result
// replace the A2A part in order; a nil or empty result drops it. When the A2A
// part's metadata adk_is_long_running is true, the non-empty id of every
// function call among its result is recorded as long-running. A nil A2A part,
// a converter error and a result that holds a nil part fail the conversion;
// the last error is prefixed with "part <i>: ", the index of the A2A part.
func convertA2AParts(ctx agent.InvocationContext, src a2a.Event, parts []*a2a.Part, conv A2APartConverter) (convertedParts, error) {
	var c convertedParts
	cctx := converterContext(ctx)
	for i, part := range parts {
		if part == nil {
			return convertedParts{}, fmt.Errorf("part %d is nil", i)
		}
		converted, err := conv(cctx, src, part)
		if err != nil {
			return convertedParts{}, err
		}
		if c.parts, err = converters.AppendConverted(c.parts, converted); err != nil {
			return convertedParts{}, fmt.Errorf("part %d: %w", i, err)
		}
		if isLongRunning, _ := part.Meta()[a2aDataPartMetaLongRunningKey].(bool); isLongRunning {
			c = c.append(convertedParts{longRunning: functionCallIDs(converted)})
		}
	}
	return c, nil
}

// functionCallIDs returns the non-empty ids of the function calls among parts, in order.
func functionCallIDs(parts []*genai.Part) []string {
	var ids []string
	for _, p := range parts {
		if p.FunctionCall != nil && p.FunctionCall.ID != "" {
			ids = append(ids, p.FunctionCall.ID)
		}
	}
	return ids
}

// eventDraft is what one conversion decided before the event exists.
type eventDraft struct {
	parts   convertedParts
	role    genai.Role
	actions peerActions
	fields  genaiFields
	// allowEmpty is true only for a task or status update in a state that ends
	// or pauses the interaction and without source parts, so that the end or
	// pause is recorded.
	allowEmpty bool
}

// build returns the event of d, or nil when d has no part, no action and no
// permission to be empty. src is the converted A2A event. Its own metadata,
// which adk-go's executor writes, is the lowest-priority source and never
// makes an event out of nothing: processA2AMeta sets the event from it first,
// then each action d sets replaces the event's, and d's GenAI fields replace
// all five fields and the custom metadata when d has any. For an artifact
// update, processA2AMeta reads the actions of the update alone and d holds the
// artifact's actions and GenAI fields, so the artifact's actions win field by
// field and the update's fill the rest.
func (d eventDraft) build(ctx agent.InvocationContext, src a2a.Event) (*session.Event, error) {
	if len(d.parts.parts) == 0 && d.actions.isZero() && !d.allowEmpty {
		return nil, nil
	}
	event := newPeerEvent(ctx)
	if len(d.parts.parts) > 0 {
		event.Content = genai.NewContentFromParts(d.parts.parts, d.role)
	}
	if len(d.parts.longRunning) > 0 {
		event.LongRunningToolIDs = d.parts.longRunning
	}
	if err := processA2AMeta(src, event); err != nil {
		return nil, fmt.Errorf("metadata processing failed: %w", err)
	}
	d.actions.apply(&event.Actions)
	if !d.fields.isZero() {
		applyPeerFields(event, d.fields, src.TaskInfo())
	}
	return event, nil
}

// isBoundaryState reports whether a task in state s has ended or paused the
// interaction, so that it is recorded even without content.
func isBoundaryState(s a2a.TaskState) bool {
	return s.Terminal() || s == a2a.TaskStateInputRequired || s == a2a.TaskStateAuthRequired
}

func messageToEvent(ctx agent.InvocationContext, msg *a2a.Message, partConverter A2APartConverter) (*session.Event, error) {
	parts, err := convertA2AParts(ctx, msg, msg.Parts, partConverter)
	if err != nil {
		return nil, fmt.Errorf("convert message: %w", err)
	}
	draft := eventDraft{
		parts:   parts,
		role:    toGenAIRole(msg.Role),
		actions: readPeerActions(msg.Metadata),
		fields:  readGenAIFields(msg.Metadata),
	}
	event, err := draft.build(ctx, msg)
	if event == nil || err != nil {
		return nil, err
	}
	event.TurnComplete = true
	return event, nil
}

// artifactEventID returns the deterministic event ID shared by every update of
// one A2A artifact within an invocation so a closing update replaces earlier
// partial chunks instead of duplicating them. It returns "" when ctx is nil,
// ctx.InvocationID() is empty, or artifactID is empty, leaving the event with
// its freshly generated ID.
func artifactEventID(ctx agent.InvocationContext, artifactID a2a.ArtifactID) string {
	if ctx == nil || artifactID == "" {
		return ""
	}
	invID := ctx.InvocationID()
	if invID == "" {
		return ""
	}
	// RFC 4122 UUIDv5 in the URL namespace over "<invocationID>:<artifactID>".
	return uuid.NewSHA1(uuid.NameSpaceURL, []byte(invID+":"+string(artifactID))).String()
}

func artifactUpdateToEvent(ctx agent.InvocationContext, update *a2a.TaskArtifactUpdateEvent, partConverter A2APartConverter) (*session.Event, error) {
	if IsPartial(update.Metadata) && update.LastChunk {
		// Partial ADK artifact reset
		return nil, nil
	}
	parts, err := convertA2AParts(ctx, update, update.Artifact.Parts, partConverter)
	if err != nil {
		return nil, fmt.Errorf("convert artifact update: %w", err)
	}
	draft := eventDraft{
		parts:   parts,
		role:    genai.RoleModel,
		actions: readPeerActions(update.Artifact.Metadata),
		fields:  readGenAIFields(update.Artifact.Metadata),
	}
	event, err := draft.build(ctx, update)
	if event == nil || err != nil {
		return nil, err
	}
	if partial, ok := update.Metadata[metadataPartialKey].(bool); ok {
		event.Partial = partial
	} else {
		// append=false, lastChunk=false: emitted as partial, caller restarts aggregation
		// append=false, lastChunk=true: emitted as non partial, caller drops aggregation
		// append=true, lastChunk=false: emitted as partial, caller updates aggregation
		// append=true, lastChunk=true: emitted as partial, caller updates and emits aggregation as non-partial
		event.Partial = update.Append || !update.LastChunk
	}
	if id := artifactEventID(ctx, update.Artifact.ID); id != "" {
		event.ID = id
	}
	return event, nil
}

func statusUpdateToEvent(ctx agent.InvocationContext, update *a2a.TaskStatusUpdateEvent, partConverter A2APartConverter) (*session.Event, error) {
	state, msg := update.Status.State, update.Status.Message
	status := splitStatusMessage(update.Status)
	parts, err := convertA2AParts(ctx, update, status.parts, partConverter)
	if err != nil {
		return nil, fmt.Errorf("convert status update: %w", err)
	}
	draft := eventDraft{
		parts:      withRequiredInputCall(converterContext(ctx), state, parts),
		role:       genai.RoleModel,
		allowEmpty: len(status.parts) == 0 && isBoundaryState(state),
	}
	if msg != nil {
		draft.actions = readPeerActions(msg.Metadata)
		draft.fields = readGenAIFields(msg.Metadata)
	}
	event, err := draft.build(ctx, update)
	if event == nil || err != nil {
		return nil, err
	}
	setErrorMessage(event, state, status.errorMessage)
	if isBoundaryState(state) {
		event.TurnComplete = true
		return event, nil
	}
	if event.Content != nil {
		markProgress(event)
	}
	return event, nil
}

func taskToEvent(ctx agent.InvocationContext, task *a2a.Task, partConverter A2APartConverter) (*session.Event, error) {
	state, msg := task.Status.State, task.Status.Message

	var artifactParts []*a2a.Part
	var actions peerActions
	var fields genaiFields
	for _, artifact := range task.Artifacts {
		if artifact == nil {
			continue
		}
		artifactParts = append(artifactParts, artifact.Parts...)
		actions = actions.merge(readPeerActions(artifact.Metadata))
		if fields.isZero() {
			fields = readGenAIFields(artifact.Metadata)
		}
	}
	parts, err := convertA2AParts(ctx, task, artifactParts, partConverter)
	if err != nil {
		return nil, fmt.Errorf("convert task: %w", err)
	}

	status := splitStatusMessage(task.Status)
	sourceParts := len(artifactParts) > 0
	if msg != nil && fields.isZero() {
		fields = readGenAIFields(msg.Metadata)
	}
	if isStatusMessageUsed(state, msg, len(artifactParts) > 0) {
		statusParts, err := convertA2AParts(ctx, task, status.parts, partConverter)
		if err != nil {
			return nil, fmt.Errorf("convert task: %w", err)
		}
		parts = parts.append(statusParts)
		sourceParts = sourceParts || len(status.parts) > 0
		actions = actions.merge(readPeerActions(msg.Metadata))
	}

	parts = withRequiredInputCall(converterContext(ctx), state, parts)
	draft := eventDraft{
		parts:      parts,
		role:       genai.RoleModel,
		actions:    actions,
		fields:     fields,
		allowEmpty: !sourceParts && isBoundaryState(state),
	}
	event, err := draft.build(ctx, task)
	if event == nil || err != nil {
		return nil, err
	}
	setErrorMessage(event, state, status.errorMessage)
	// A completed, failed or canceled task is the remote agent's final response,
	// even when its artifacts replay the peer's tool calls, as an ADK peer's do.
	// Those function call and response parts would otherwise make
	// IsFinalResponse report false. These are the three states adk-python's
	// convert_a2a_task_to_event checks (to_adk_event.py). a2a-go also treats
	// rejected as terminal, but it is left out here to match Python, so this is
	// not task.Status.State.Terminal().
	switch state {
	case a2a.TaskStateCompleted, a2a.TaskStateFailed, a2a.TaskStateCanceled:
		if event.Content != nil {
			event.Actions.SkipSummarization = true
		}
	}
	event.TurnComplete = isBoundaryState(state)
	return event, nil
}

// isStatusMessageUsed reports whether the parts and actions of a task's status
// message are part of the task's event: when the task waits for input or
// authentication, and when the artifacts have no parts and the state ends the
// interaction. hasArtifactParts counts the artifacts' A2A parts before
// conversion.
func isStatusMessageUsed(state a2a.TaskState, msg *a2a.Message, hasArtifactParts bool) bool {
	if msg == nil {
		return false
	}
	switch state {
	case a2a.TaskStateInputRequired, a2a.TaskStateAuthRequired:
		return true
	}
	return !hasArtifactParts && isBoundaryState(state)
}

// statusMessage is a status message's parts to convert, and the error text a
// failed status carries.
type statusMessage struct {
	parts        []*a2a.Part
	errorMessage string
}

// splitStatusMessage takes the error text of a failed status from the first
// part of its message. It leaves that part out of the parts when it is marked
// adk_is_error_message, the way servers of earlier adk-go versions wrote it;
// adk-go's executor writes the error text unmarked, and an unmarked part stays
// in the parts.
func splitStatusMessage(status a2a.TaskStatus) statusMessage {
	if status.Message == nil {
		return statusMessage{}
	}
	parts := status.Message.Parts
	if status.State != a2a.TaskStateFailed || len(parts) == 0 || parts[0] == nil || parts[0].Text() == "" {
		return statusMessage{parts: parts}
	}
	result := statusMessage{parts: parts, errorMessage: parts[0].Text()}
	if isErrMessage, _ := parts[0].Metadata[metadataIsErrMessageKey].(bool); isErrMessage {
		result.parts = parts[1:]
	}
	return result
}

func setErrorMessage(event *session.Event, state a2a.TaskState, errorMessage string) {
	if state != a2a.TaskStateFailed {
		return
	}
	if errorMessage == "" {
		errorMessage = "a2a task failed"
	}
	event.ErrorMessage = errorMessage
}

// markProgress marks the content of a status update that neither ends nor
// pauses the interaction as partial, and its text as thought.
func markProgress(event *session.Event) {
	for _, p := range event.Content.Parts {
		if p.Text != "" {
			p.Thought = true
		}
	}
	event.Partial = true
}

func toGenAIRole(role a2a.MessageRole) genai.Role {
	if role == a2a.MessageRoleUser {
		return genai.RoleUser
	} else {
		return genai.RoleModel
	}
}
