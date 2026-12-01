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

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/log"

	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

const invocationAbortedErrorCode = "INVOCATION_ABORTED"

func isAbortEvent(ev *session.Event) bool {
	return ev != nil && ev.ErrorCode == invocationAbortedErrorCode
}

type eventToArtifactTransform interface {
	transform(event *session.Event, parts []*a2a.Part, meta map[string]any) (*a2a.TaskArtifactUpdateEvent, error)
	makeFinalUpdate() *a2a.TaskArtifactUpdateEvent
}

type eventProcessor struct {
	reqCtx        *a2asrv.ExecutorContext
	meta          invocationMeta
	partConverter GenAIPartConverter

	// terminalActions is used to keep track of escalate and agent transfer actions on processed events.
	// It is then gets passed to caller through with metadata of a terminal event.
	// This is done to make sure the caller processes it, since intermediate events without parts might be ignored.
	terminalActions session.EventActions

	// recovery tracks which error events of the run are still unresolved.
	recovery errorRecoveryTracker

	// failures holds the failed status update of every error event, in emission order. The update of the first
	// one whose event is unresolved when the run ends is sent as the final Task status update, after the whole
	// ADK response is saved as an A2A artifact.
	failures []recordedFailure

	// canceled holds the canceled status update built from the last
	// invocation-aborted event observed during the run, if any.
	canceled *a2a.TaskStatusUpdateEvent

	// aborted reports whether the execution's abort signal fired.
	aborted bool

	// inputRequiredProcessor is used to postpone sending input-required in response to long-running function tool calls.
	// inputRequiredProcessor.event will be sent as the final Task status update if no failure is unresolved.
	inputRequiredProcessor *inputRequiredProcessor

	// eventToArtifact is used to convert ADK events to A2A TaskArtifactUpdateEvents.
	eventToArtifact eventToArtifactTransform

	// converter replaces the default conversion of an event to an artifact update when it is not nil.
	converter ADKEventConverter

	// current is the last event collect returned: the ADK event being converted, without its long-running parts.
	current *session.Event

	// publishedArtifacts holds the ids of the artifact updates published after the after-event hooks. It is nil
	// when the run has no after-event hook, and every partial-artifact reset is then published.
	publishedArtifacts map[a2a.ArtifactID]bool

	// exposeErrorDetails controls whether raw error messages are sent in failed task status events.
	exposeErrorDetails bool
}

func newEventProcessor(
	reqCtx *a2asrv.ExecutorContext,
	meta invocationMeta,
	converter GenAIPartConverter,
	transform eventToArtifactTransform,
	exposeErrorDetails bool,
) *eventProcessor {
	return &eventProcessor{
		inputRequiredProcessor: newInputRequiredProcessor(reqCtx, converter),
		partConverter:          converter,
		reqCtx:                 reqCtx,
		meta:                   meta,
		eventToArtifact:        transform,
		exposeErrorDetails:     exposeErrorDetails,
	}
}

// processAll returns the A2A events to publish for event: the artifact update of the default conversion, or the
// result of the converter. Either way it records the terminal actions, an error event and the long-running calls of
// event. An error of the converter, or a result it returns that [validateConverterEvents] rejects, is returned as a
// [verbatimError].
func (p *eventProcessor) processAll(ctx context.Context, event *session.Event) ([]a2a.Event, error) {
	if event == nil {
		return nil, nil
	}
	if isAbortEvent(event) {
		return nil, p.recordCanceled(event)
	}
	if p.converter == nil {
		artifact, err := p.process(ctx, event)
		if err != nil || artifact == nil {
			return nil, err
		}
		return []a2a.Event{artifact}, nil
	}
	filtered, eventMeta, err := p.collect(ctx, event)
	if err != nil {
		return nil, err
	}
	if hasError(event) {
		parts, err := p.convertParts(ctx, filtered)
		if err != nil {
			return nil, err
		}
		p.recordError(event, eventMeta, parts)
	}
	events, err := p.converter(ctx, filtered)
	if err != nil {
		return nil, verbatimError{err: err}
	}
	if err := validateConverterEvents(events); err != nil {
		return nil, verbatimError{err: err}
	}
	return events, nil
}

func (p *eventProcessor) process(ctx context.Context, event *session.Event) (*a2a.TaskArtifactUpdateEvent, error) {
	if event == nil {
		return nil, nil
	}

	source := event
	event, eventMeta, err := p.collect(ctx, event)
	if err != nil {
		return nil, err
	}

	parts, err := p.convertParts(ctx, event)
	if err != nil {
		return nil, err
	}
	if hasError(source) {
		p.recordError(source, eventMeta, parts)
	}
	if len(parts) == 0 {
		return nil, nil
	}
	result, err := p.eventToArtifact.transform(event, parts, eventMeta)
	if err != nil {
		return nil, err
	}

	return result, nil
}

// collect records the terminal actions, the error recovery state and the long-running calls of event, and returns
// event without its long-running parts together with the metadata of event. It keeps the returned event in p.current.
func (p *eventProcessor) collect(ctx context.Context, event *session.Event) (*session.Event, map[string]any, error) {
	p.updateTerminalActions(event)
	p.recovery.observe(event)

	eventMeta, err := toEventMeta(p.meta, event)
	if err != nil {
		return nil, nil, err
	}

	event, err = p.inputRequiredProcessor.process(ctx, event)
	if err != nil {
		return nil, nil, fmt.Errorf("input required processing failed: %w", err)
	}
	p.current = event
	return event, eventMeta, nil
}

func hasError(event *session.Event) bool {
	return event.ErrorCode != "" || event.ErrorMessage != ""
}

// recordedFailure is the failed status update of one error event, paired with the event the runner yielded.
type recordedFailure struct {
	source *session.Event
	cause  error
	update *a2a.TaskStatusUpdateEvent
}

// recordError appends a failure for every error event. source is the event the runner yielded;
// parts are the converted parts of the event after its long-running parts were removed, appended to the
// failed status message.
func (p *eventProcessor) recordError(source *session.Event, eventMeta map[string]any, parts []*a2a.Part) {
	// terminal event might add additional keys to its metadata when it's dispatched and these changes should
	// not be reflected in this event's metadata
	terminalEventMeta := maps.Clone(eventMeta)
	cause := errorFromResponse(&source.LLMResponse)
	// Model error events always relay the event's error text, while uncaught runner errors honor exposeErrorDetails.
	update := toTaskFailedUpdateEvent(p.reqCtx, cause, terminalEventMeta, true)
	update.Status.Message.Parts = append(update.Status.Message.Parts, parts...)
	p.failures = append(p.failures, recordedFailure{source: source, cause: cause, update: update})
}

// recordCanceled builds and stores a canceled status update for an
// invocation-aborted event, overwriting any earlier canceled update so the last
// abort event wins.
func (p *eventProcessor) recordCanceled(source *session.Event) error {
	eventMeta, err := toEventMeta(p.meta, source)
	if err != nil {
		return err
	}
	p.canceled = toTaskStatusErrorEvent(p.reqCtx, a2a.TaskStateCanceled, errorFromResponse(&source.LLMResponse), eventMeta)
	return nil
}

// unresolvedFailure returns the update of the first recorded failure whose source is unresolved, or nil.
func (p *eventProcessor) unresolvedFailure() *a2a.TaskStatusUpdateEvent {
	for _, f := range p.failures {
		if p.recovery.isUnresolved(f.source) {
			return f.update
		}
	}
	return nil
}

// unresolvedFailureCause returns the cause of the first recorded failure whose source is unresolved, or nil.
func (p *eventProcessor) unresolvedFailureCause() error {
	if p.canceled != nil || p.aborted {
		return nil
	}
	for _, f := range p.failures {
		if p.recovery.isUnresolved(f.source) {
			return f.cause
		}
	}
	return nil
}

// errNoLongRunningParts is the failure of a run whose long-running function calls all converted to no A2A part.
var errNoLongRunningParts = errors.New("Long-running function calls produced no A2A response parts") //nolint:staticcheck // A2A clients read the text in the failed status, and tests compare it.

// errDefaultErrorMessage is the failed status text of an error event that has an error code and an empty message.
var errDefaultErrorMessage = errors.New("An error occurred during processing") //nolint:staticcheck // the text is part of the wire contract A2A clients read.

// finalError returns the failure that replaces the final status of a run that ended normally: nil when the run
// was canceled or aborted, when an error event is unresolved (its failure is the final status), or when no
// collected long-running part was dropped.
func (p *eventProcessor) finalError() error {
	if p.canceled != nil || p.aborted || p.unresolvedFailure() != nil || !p.inputRequiredProcessor.droppedAll() {
		return nil
	}
	return errNoLongRunningParts
}

// makeFinalArtifactUpdate returns the partial-artifact reset of the run, or nil when there is none. When the run
// records published artifacts, it returns the reset only for an artifact of which an update was published.
func (p *eventProcessor) makeFinalArtifactUpdate() *a2a.TaskArtifactUpdateEvent {
	reset := p.eventToArtifact.makeFinalUpdate()
	if reset == nil || p.publishedArtifacts == nil || p.publishedArtifacts[reset.Artifact.ID] {
		return reset
	}
	return nil
}

func (p *eventProcessor) makeFinalStatusUpdate() *a2a.TaskStatusUpdateEvent {
	if p.canceled != nil {
		p.canceled.Metadata = setActionsMeta(p.canceled.Metadata, p.terminalActions)
		return p.canceled
	}
	if p.aborted {
		ev := a2a.NewStatusUpdateEvent(p.reqCtx, a2a.TaskStateCanceled, nil)
		baseMetaCopy := maps.Clone(p.meta.eventMeta)
		ev.Metadata = setActionsMeta(baseMetaCopy, p.terminalActions)
		return ev
	}
	if failed := p.unresolvedFailure(); failed != nil {
		failed.Metadata = setActionsMeta(failed.Metadata, p.terminalActions)
		return failed
	}
	if event := p.inputRequiredProcessor.event; event != nil {
		event.Metadata = setActionsMeta(mergeMeta(event.Metadata, p.meta.eventMeta), p.terminalActions)
		return event
	}

	ev := a2a.NewStatusUpdateEvent(p.reqCtx, a2a.TaskStateCompleted, nil)
	// we're modifying base processor metadata which might have been sent with one of the previous events.
	// this update shouldn't be reflected in the sent events' metadata.
	baseMetaCopy := maps.Clone(p.meta.eventMeta)
	ev.Metadata = setActionsMeta(baseMetaCopy, p.terminalActions)
	return ev
}

func (p *eventProcessor) makeTaskFailedEvent(ctx context.Context, cause error, event *session.Event) *a2a.TaskStatusUpdateEvent {
	if !p.exposeErrorDetails && !errors.Is(cause, errNoLongRunningParts) {
		log.Warn(ctx, defaultFailedTaskMessage, "error", cause)
	}
	meta := p.meta.eventMeta
	if event != nil {
		if eventMeta, err := toEventMeta(p.meta, event); err != nil {
			log.Warn(ctx, "failed to convert event metadata for task failed event", "cause", err)
		} else {
			meta = eventMeta
		}
	}
	expose := p.exposeErrorDetails || errors.Is(cause, errNoLongRunningParts)
	return toTaskFailedUpdateEvent(p.reqCtx, cause, meta, expose)
}

func (p *eventProcessor) updateTerminalActions(event *session.Event) {
	p.terminalActions.Escalate = p.terminalActions.Escalate || event.Actions.Escalate
	if event.Actions.TransferToAgent != "" {
		p.terminalActions.TransferToAgent = event.Actions.TransferToAgent
	}
}

func (p *eventProcessor) convertParts(ctx context.Context, event *session.Event) ([]*a2a.Part, error) {
	return convertEventParts(ctx, event, p.partConverter)
}

// convertEventParts converts the content parts of event with conv, or with [ToA2AParts] and the event's
// LongRunningToolIDs when conv is nil. The parts conv returns for a part replace it in order; a part for
// which conv returns nil or an empty slice is left out. A result that holds a nil part is an error prefixed
// with "part <i>: ", the index of the event part.
func convertEventParts(ctx context.Context, event *session.Event, conv GenAIPartConverter) ([]*a2a.Part, error) {
	if event.Content == nil || len(event.Content.Parts) == 0 {
		return nil, nil
	}
	parts := event.Content.Parts
	if conv == nil {
		return ToA2AParts(parts, event.LongRunningToolIDs)
	}
	result := make([]*a2a.Part, 0, len(parts))
	for i, part := range parts {
		converted, err := conv(ctx, event, part)
		if err != nil {
			return nil, err
		}
		if result, err = converters.AppendConverted(result, converted); err != nil {
			return nil, fmt.Errorf("part %d: %w", i, err)
		}
	}
	return result, nil
}

const defaultFailedTaskMessage = "agent run failed"

func toTaskFailedUpdateEvent(task a2a.TaskInfoProvider, cause error, meta map[string]any, exposeErrorDetails bool) *a2a.TaskStatusUpdateEvent {
	msgCause := errors.New(defaultFailedTaskMessage)
	if exposeErrorDetails && cause != nil {
		msgCause = cause
	}
	return toTaskStatusErrorEvent(task, a2a.TaskStateFailed, msgCause, meta)
}

func toTaskStatusErrorEvent(task a2a.TaskInfoProvider, state a2a.TaskState, cause error, meta map[string]any) *a2a.TaskStatusUpdateEvent {
	msgPart := a2a.NewTextPart(cause.Error())
	msg := a2a.NewMessageForTask(a2a.MessageRoleAgent, task, msgPart)
	ev := a2a.NewStatusUpdateEvent(task, state, msg)
	ev.Metadata = meta
	return ev
}

// errorFromResponse returns the failure of an error event: its text is resp.ErrorMessage as it is, or the
// text of errDefaultErrorMessage when the message is empty.
func errorFromResponse(resp *model.LLMResponse) error {
	if resp.ErrorMessage == "" {
		return errDefaultErrorMessage
	}
	return errors.New(resp.ErrorMessage)
}
