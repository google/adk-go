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

package adka2a

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
)

const (
	taskFailedErrorCode    = "A2A_TASK_FAILED"
	taskFailedErrorMessage = "Remote agent task failed"
)

// LegacyMessageToSessionEvent converts an A2A message to a session event by
// the legacy rules, the rules for a peer whose responses do not carry
// [ADKExtensionURI]. It always returns an event.
//
// ctx may be nil; it must not be a typed nil. The event takes its invocation
// id and branch from ctx; for a nil ctx it gets a fresh invocation id and no
// branch. The author is author, or "a2a agent" when author is empty; ctx's
// agent is never used as the author.
//
// The event's content has role "user" for a user message and "model" for any
// other role, the unset role included. Its parts are msg's parts converted in
// order; they are an empty, non-nil slice when msg has no parts or the
// converter dropped them all. The ids of every function call among the parts
// converted from a part whose metadata adk_is_long_running is true become
// LongRunningToolIDs, in first-seen order without duplicates and without empty
// ids; it is nil when there are none. msg's metadata, task id and context id
// are not read, so the event's actions, custom metadata, GenAI metadata, error
// fields, Partial and TurnComplete are left at their zero values.
//
// partConverter may be nil, meaning [ToGenAIPart]. It is called once per part,
// in order, with ctx (or [context.Background] when ctx is nil) and msg as the
// A2A event. The parts of a result replace the part in order; a nil or empty
// result drops the part. A nil msg returns an error. A nil part or a converter
// error fails the conversion with an error that wraps the converter's error,
// and a result that holds a nil part fails it with "convert message: part <i>:
// part converter returned a nil part at index <j>", where i is the index of
// the part in msg and j the index in the result. msg is never modified, and
// the result shares no map or slice with it. Safe for concurrent use when
// partConverter is.
//
// EXPERIMENTAL: LegacyMessageToSessionEvent is experimental; its API and behavior may change or be removed in a later version.
func LegacyMessageToSessionEvent(ctx agent.InvocationContext, msg *a2a.Message, author string, partConverter A2APartConverter) (*session.Event, error) {
	if msg == nil {
		return nil, errors.New("a2a message is nil")
	}
	event, err := legacyMessageEvent(ctx, msg, msg.Role, msg.Parts, author, legacyPartConverter(partConverter))
	if err != nil {
		return nil, fmt.Errorf("convert message: %w", err)
	}
	return event, nil
}

// LegacyTaskToSessionEvent converts an A2A task to a session event by the
// legacy rules, the rules for a peer whose responses do not carry
// [ADKExtensionURI]. It always returns an event.
//
// The event shows one message of the task, chosen in this order: the parts of
// every non-nil artifact in task order (with role "model"), even when all
// artifacts have no parts; else the status message, when it has at least one
// part; else the last history message whose role is agent. A nil element of
// Artifacts or History is skipped. The chosen message is converted as
// [LegacyMessageToSessionEvent] converts it, with task as the A2A event the
// part converter receives, and the event's SkipSummarization is set when the
// state is completed, failed or canceled and the content has at least one part.
// Long-running ids are kept in every state. With nothing to show, the event
// has author, invocation id and branch only.
//
// When the task's state is failed, ErrorCode is set to A2A_TASK_FAILED and
// ErrorMessage is the text of every content part concatenated without a
// separator (thought parts included), or "Remote agent task failed" when that
// text is empty or the event has no content. For every other state, ErrorCode
// and ErrorMessage are left empty.
//
// ctx, author and partConverter mean what they mean for
// [LegacyMessageToSessionEvent]. The task's metadata, the status message's
// metadata and the task and context ids are not read, an input-required or
// auth-required task gets no synthetic function call, and CustomMetadata,
// Partial and TurnComplete are left unset. A nil task returns an error. A nil
// part in the chosen message or a converter error fails the conversion with an
// error that wraps the converter's error. task is never modified. Safe for
// concurrent use when partConverter is.
func LegacyTaskToSessionEvent(ctx agent.InvocationContext, task *a2a.Task, author string, partConverter A2APartConverter) (*session.Event, error) {
	if task == nil {
		return nil, errors.New("a2a task is nil")
	}
	return legacyTaskEvent(ctx, task, author, legacyPartConverter(partConverter))
}

// LegacyResponseToSessionEvent converts one response item of a peer whose
// responses do not carry [ADKExtensionURI] to a session event, as the remote
// agent of agent/remoteagent/v2 does for such a peer. item is an *a2a.Task,
// *a2a.Message, *a2a.TaskStatusUpdateEvent or *a2a.TaskArtifactUpdateEvent.
//
// The event is authored by ctx's agent with ctx's invocation id and branch;
// for a nil ctx it is authored by "a2a agent" with a fresh invocation id and
// no branch. ctx must not be a typed nil. The result is an event, (nil, nil)
// when the item has nothing to record, or an error.
//
//   - A task gives the event of [LegacyTaskToSessionEvent]. When it has
//     content, every part is marked thought in the submitted and working
//     states.
//   - A status update whose message has at least one part gives that message
//     converted as [LegacyMessageToSessionEvent] converts it, with the same
//     thought marking by the update's state. Without message parts it gives
//     an event with no content when the state ends or pauses the interaction
//     (completed, failed, canceled, rejected, input-required, auth-required),
//     and (nil, nil) otherwise. When the update's state is failed, ErrorCode is
//     set to A2A_TASK_FAILED and ErrorMessage is the text of every content part
//     concatenated without a separator (thought parts included), or
//     "Remote agent task failed" when that text is empty or the event has no
//     content.
//   - An artifact update gives a model-role event of the update's own parts,
//     partial unless the update is the last chunk; Append and the update's
//     metadata are not read. An update without parts gives (nil, nil). When
//     ctx is non-nil with non-empty ctx.InvocationID() and Artifact.ID, the
//     event's ID is deterministically derived from the invocation ID and
//     artifact ID so every chunk of one artifact within an invocation shares
//     one event ID; otherwise, and for all other item types, the event keeps a
//     freshly generated ID.
//   - A message gives the event of [LegacyMessageToSessionEvent].
//
// In the input-required and auth-required states a task or status update
// event with content and no long-running id gets a function call named
// mock_function_call_for_required_user_input or
// mock_function_call_for_required_user_auth in place of its last text or data
// part, and that call's id as its only long-running id. TurnComplete is true
// for a message and for a task or status update in a state that ends or
// pauses the interaction, and false otherwise.
//
// The event's custom metadata holds the item's ids: for a task, status update
// or artifact update, the task id under a2a:task_id, even when it is empty,
// and the context id under a2a:context_id when it is not empty; for a
// message, only the context id under a2a:context_id when it is not empty, and
// an empty, non-nil map when it is. Last, when at least one part of the
// content is not a thought, the thought parts are removed; content whose parts
// are all thoughts is kept as it is. Thought removal runs after failed-event
// marking, so a thought part's text stays in ErrorMessage even when removed
// from mixed content.
//
// partConverter may be nil, meaning [ToGenAIPart]; it receives item as the A2A
// event in every case. The parts of a result replace the part in order; a nil
// or empty result drops the part. A nil or typed-nil item, an artifact update
// without an artifact, or an item of another type returns an error. A nil part
// or a converter error fails the conversion with an error that wraps the
// converter's error, and so does a result that holds a nil part. item is never
// modified. Safe for concurrent use when partConverter is.
//
// EXPERIMENTAL: LegacyResponseToSessionEvent is experimental; its API and behavior may change or be removed in a later version.
func LegacyResponseToSessionEvent(ctx agent.InvocationContext, item a2a.Event, partConverter A2APartConverter) (*session.Event, error) {
	conv := legacyPartConverter(partConverter)
	author := legacyResponseAuthor(ctx)
	var event *session.Event
	var err error
	switch v := item.(type) {
	case nil:
		return nil, errors.New("a2a event is nil")
	case *a2a.Task:
		if v == nil {
			return nil, errors.New("a2a task is nil")
		}
		event, err = legacyTaskResponse(ctx, v, author, conv)
	case *a2a.Message:
		if v == nil {
			return nil, errors.New("a2a message is nil")
		}
		event, err = legacyMessageResponse(ctx, v, author, conv)
	case *a2a.TaskStatusUpdateEvent:
		if v == nil {
			return nil, errors.New("a2a status update is nil")
		}
		event, err = legacyStatusUpdateResponse(ctx, v, author, conv)
	case *a2a.TaskArtifactUpdateEvent:
		if v == nil {
			return nil, errors.New("a2a artifact update is nil")
		}
		if v.Artifact == nil {
			return nil, errors.New("a2a artifact update has no artifact")
		}
		event, err = legacyArtifactUpdateResponse(ctx, v, author, conv)
	default:
		return nil, fmt.Errorf("unknown event type: %T", v)
	}
	if event == nil || err != nil {
		return nil, err
	}
	removeThoughtsFromMixedContent(event)
	return event, nil
}

// legacyPartConverter returns conv, or a converter that calls [ToGenAIPart]
// when conv is nil.
func legacyPartConverter(conv A2APartConverter) A2APartConverter {
	if conv != nil {
		return conv
	}
	return func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		return converters.Single(ToGenAIPart(part))
	}
}

// legacyResponseAuthor is the author of a response item's event: ctx's agent,
// or peerEventAuthor for a nil ctx.
func legacyResponseAuthor(ctx agent.InvocationContext) string {
	if ctx == nil {
		return peerEventAuthor
	}
	return ctx.Agent().Name()
}

// newLegacyEvent returns an event with ctx's invocation id and branch, authored
// by author, or by peerEventAuthor when author is empty.
func newLegacyEvent(ctx agent.InvocationContext, author string) *session.Event {
	event := newPeerEvent(ctx)
	event.Author = cmp.Or(author, peerEventAuthor)
	return event
}

// legacyMessageEvent returns the event of a message with role and parts, whose
// parts the converter receives with src as the A2A event. The content is never
// nil and its parts are an empty slice when none converts. The error is the
// part conversion's, unwrapped.
func legacyMessageEvent(ctx agent.InvocationContext, src a2a.Event, role a2a.MessageRole, parts []*a2a.Part, author string, conv A2APartConverter) (*session.Event, error) {
	converted, err := convertA2AParts(ctx, src, parts, conv)
	if err != nil {
		return nil, err
	}
	contentParts := converted.parts
	if contentParts == nil {
		contentParts = []*genai.Part{}
	}
	event := newLegacyEvent(ctx, author)
	event.Content = &genai.Content{Role: string(toGenAIRole(role)), Parts: contentParts}
	event.LongRunningToolIDs = converted.longRunning
	return event, nil
}

// legacyTaskSource returns the role and parts a task's event shows: the parts
// of every non-nil artifact in task order, else the status message when it has
// parts, else the last non-nil agent message of the history. ok is false when
// there is none.
func legacyTaskSource(task *a2a.Task) (role a2a.MessageRole, parts []*a2a.Part, ok bool) {
	var hasArtifact bool
	for _, artifact := range task.Artifacts {
		if artifact != nil {
			hasArtifact = true
			parts = append(parts, artifact.Parts...)
		}
	}
	if hasArtifact {
		return a2a.MessageRoleAgent, parts, true
	}
	if msg := task.Status.Message; msg != nil && len(msg.Parts) > 0 {
		return msg.Role, msg.Parts, true
	}
	for _, msg := range slices.Backward(task.History) {
		if msg != nil && msg.Role == a2a.MessageRoleAgent {
			return msg.Role, msg.Parts, true
		}
	}
	return "", nil, false
}

// markTaskFailed sets ErrorCode and ErrorMessage on event when state is
// a2a.TaskStateFailed, and does nothing for any other state. event is non-nil
// and holds no error code or message yet. The message is the text of
// event.Content's parts concatenated without a separator, or
// taskFailedErrorMessage when that text is empty or the event has no content.
func markTaskFailed(event *session.Event, state a2a.TaskState) {
	if state != a2a.TaskStateFailed {
		return
	}
	event.ErrorCode = taskFailedErrorCode
	event.ErrorMessage = cmp.Or(strings.Join(utils.TextParts(event.Content), ""), taskFailedErrorMessage)
}

func legacyTaskEvent(ctx agent.InvocationContext, task *a2a.Task, author string, conv A2APartConverter) (*session.Event, error) {
	role, parts, ok := legacyTaskSource(task)
	if !ok {
		event := newLegacyEvent(ctx, author)
		markTaskFailed(event, task.Status.State)
		return event, nil
	}
	event, err := legacyMessageEvent(ctx, task, role, parts, author, conv)
	if err != nil {
		return nil, fmt.Errorf("convert task message: %w", err)
	}
	// Rejected is terminal in a2a-go but does not skip summarization.
	switch task.Status.State {
	case a2a.TaskStateCompleted, a2a.TaskStateFailed, a2a.TaskStateCanceled:
		if len(event.Content.Parts) > 0 {
			event.Actions.SkipSummarization = true
		}
	}
	markTaskFailed(event, task.Status.State)
	return event, nil
}

func legacyTaskResponse(ctx agent.InvocationContext, task *a2a.Task, author string, conv A2APartConverter) (*session.Event, error) {
	event, err := legacyTaskEvent(ctx, task, author, conv)
	if err != nil {
		return nil, err
	}
	shapeLegacyContent(ctx, event, task.Status.State)
	event.TurnComplete = isBoundaryState(task.Status.State)
	stampLegacyIDs(event, task.ID, task.ContextID)
	return event, nil
}

func legacyMessageResponse(ctx agent.InvocationContext, msg *a2a.Message, author string, conv A2APartConverter) (*session.Event, error) {
	event, err := LegacyMessageToSessionEvent(ctx, msg, author, conv)
	if err != nil {
		return nil, err
	}
	event.TurnComplete = true
	event.CustomMetadata = map[string]any{}
	if msg.ContextID != "" {
		event.CustomMetadata[customMetaContextIDKey] = msg.ContextID
	}
	return event, nil
}

func legacyStatusUpdateResponse(ctx agent.InvocationContext, update *a2a.TaskStatusUpdateEvent, author string, conv A2APartConverter) (*session.Event, error) {
	state, msg := update.Status.State, update.Status.Message
	var event *session.Event
	switch {
	case msg != nil && len(msg.Parts) > 0:
		var err error
		event, err = legacyMessageEvent(ctx, update, msg.Role, msg.Parts, author, conv)
		if err != nil {
			return nil, fmt.Errorf("convert status update: %w", err)
		}
		shapeLegacyContent(ctx, event, state)
	case isBoundaryState(state):
		event = newLegacyEvent(ctx, author)
	default:
		return nil, nil
	}
	markTaskFailed(event, state)
	event.TurnComplete = isBoundaryState(state)
	stampLegacyIDs(event, update.TaskID, update.ContextID)
	return event, nil
}

func legacyArtifactUpdateResponse(ctx agent.InvocationContext, update *a2a.TaskArtifactUpdateEvent, author string, conv A2APartConverter) (*session.Event, error) {
	if len(update.Artifact.Parts) == 0 {
		return nil, nil
	}
	event, err := legacyMessageEvent(ctx, update, a2a.MessageRoleAgent, update.Artifact.Parts, author, conv)
	if err != nil {
		return nil, fmt.Errorf("convert artifact update: %w", err)
	}
	event.Partial = !update.LastChunk
	if id := artifactEventID(ctx, update.Artifact.ID); id != "" {
		event.ID = id
	}
	stampLegacyIDs(event, update.TaskID, update.ContextID)
	return event, nil
}

// shapeLegacyContent marks every part of the content as thought in the
// submitted and working states, and applies withRequiredInputCall to all parts
// in the input-required and auth-required states. An event without content is
// left as it is.
func shapeLegacyContent(ctx agent.InvocationContext, event *session.Event, state a2a.TaskState) {
	if event.Content == nil {
		return
	}
	if state == a2a.TaskStateSubmitted || state == a2a.TaskStateWorking {
		for _, part := range event.Content.Parts {
			part.Thought = true
		}
	}
	shaped := withRequiredInputCall(converterContext(ctx), state, convertedParts{parts: event.Content.Parts, longRunning: event.LongRunningToolIDs})
	event.Content.Parts, event.LongRunningToolIDs = shaped.parts, shaped.longRunning
}

// stampLegacyIDs writes the task id under a2a:task_id, even when it is empty,
// and the context id under a2a:context_id when it is not empty.
func stampLegacyIDs(event *session.Event, taskID a2a.TaskID, contextID string) {
	event.CustomMetadata = map[string]any{customMetaTaskIDKey: string(taskID)}
	if contextID != "" {
		event.CustomMetadata[customMetaContextIDKey] = contextID
	}
}

// removeThoughtsFromMixedContent keeps only the parts that are not thoughts
// when the content has at least one such part. Content whose parts are all
// thoughts, a submitted or working task's progress, is kept whole.
func removeThoughtsFromMixedContent(event *session.Event) {
	if event.Content == nil {
		return
	}
	var kept []*genai.Part
	for _, part := range event.Content.Parts {
		if !part.Thought {
			kept = append(kept, part)
		}
	}
	if len(kept) > 0 {
		event.Content.Parts = kept
	}
}
