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
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/log"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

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

	// failedEvent is used to postpone sending a terminal event until the whole ADK response is saved as an A2A artifact.
	// Will be sent as the final Task status update if not nil.
	failedEvent *a2a.TaskStatusUpdateEvent

	// failedCause records the raw error cause of a failure.
	failedCause error

	// inputRequiredProcessor is used to postpone sending input-required in response to long-running function tool calls.
	// inputRequiredProcessor.event will be sent as the final Task status update if failedEvent is nil.
	inputRequiredProcessor *inputRequiredProcessor

	// eventToArtifact is used to convert ADK events to A2A TaskArtifactUpdateEvents.
	eventToArtifact eventToArtifactTransform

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

func (p *eventProcessor) process(ctx context.Context, event *session.Event) (*a2a.TaskArtifactUpdateEvent, error) {
	if event == nil {
		return nil, nil
	}

	p.updateTerminalActions(event)

	eventMeta, err := toEventMeta(p.meta, event)
	if err != nil {
		return nil, err
	}

	event, err = p.inputRequiredProcessor.process(ctx, event)
	if err != nil {
		return nil, fmt.Errorf("input required processing failed: %w", err)
	}

	parts, err := p.convertParts(ctx, event)
	if err != nil {
		return nil, err
	}

	resp := event.LLMResponse
	if resp.ErrorCode != "" || resp.ErrorMessage != "" {
		remoteFailure := isRemoteAgentFailure(event)
		if remoteFailure && !p.exposeErrorDetails {
			stripRedactedResponseMeta(eventMeta)
			if resp.ErrorMessage != "" {
				// Guard even subsequent failure events in the same invocation so a second
				// non-ADK peer failure cannot leak raw error text in Status.Message.Parts.
				// TODO(#2733): consider whether all parts — including non-text DataPart/FilePart —
				// should be dropped by default when ExposeErrorDetails is false.
				parts = dropTextParts(parts)
			}
		}
		// TODO(yarolegovich): consider merging responses if multiple errors can be produced during an invocation
		if p.failedEvent == nil {
			// terminal event might add additional keys to its metadata when it's dispatched and these changes should
			// not be reflected in this event's metadata
			terminalEventMeta := maps.Clone(eventMeta)
			err := errorFromResponse(&resp)
			p.failedCause = err
			if remoteFailure {
				// Diverges from adk-python (from_adk_event.py:127-132) for relayed remote
				// A2A peer failures: events.go maps TaskStateFailed messages into
				// event.ErrorMessage, which must be redacted by default to avoid leaking
				// downstream peer internals across trust domains.
				if !p.exposeErrorDetails {
					log.Warn(ctx, "agent run failed", "error", err)
				}
				p.failedEvent = toTaskFailedUpdateEvent(p.reqCtx, err, terminalEventMeta, p.exposeErrorDetails)
			} else {
				// Matches adk-python (from_adk_event.py:127-132), which still relays
				// model error responses (event.error_message) to the peer while redacting
				// uncaught runner exceptions.
				p.failedEvent = toTaskFailedUpdateEvent(p.reqCtx, err, terminalEventMeta, true)
			}
			p.failedEvent.Status.Message.Parts = append(p.failedEvent.Status.Message.Parts, parts...)
		}
		if remoteFailure && resp.ErrorMessage != "" {
			// Keep relayed failure parts on Status.Message.Parts only so a forwarding
			// executor with ExposeErrorDetails: true does not re-emit them as artifacts
			// that an upstream ExposeErrorDetails: false executor would relay unredacted.
			// Subsequent remote failures after p.failedEvent is set are also dropped here.
			return nil, nil
		}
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

func (p *eventProcessor) makeFinalArtifactUpdate() *a2a.TaskArtifactUpdateEvent {
	return p.eventToArtifact.makeFinalUpdate()
}

func (p *eventProcessor) makeFinalStatusUpdate() *a2a.TaskStatusUpdateEvent {
	for _, event := range []*a2a.TaskStatusUpdateEvent{p.failedEvent, p.inputRequiredProcessor.event} {
		if event != nil {
			event.Metadata = setActionsMeta(event.Metadata, p.terminalActions)
			return event
		}
	}

	ev := a2a.NewStatusUpdateEvent(p.reqCtx, a2a.TaskStateCompleted, nil)
	// we're modifying base processor metadata which might have been sent with one of the previous events.
	// this update shouldn't be reflected in the sent events' metadata.
	baseMetaCopy := maps.Clone(p.meta.eventMeta)
	ev.Metadata = setActionsMeta(baseMetaCopy, p.terminalActions)
	return ev
}

func (p *eventProcessor) makeTaskFailedEvent(ctx context.Context, cause error, event *session.Event) *a2a.TaskStatusUpdateEvent {
	p.failedCause = cause
	if !p.exposeErrorDetails {
		log.Warn(ctx, "agent run failed", "error", cause)
	}
	meta := p.meta.eventMeta
	if event != nil {
		if eventMeta, err := toEventMeta(p.meta, event); err != nil {
			log.Warn(ctx, "failed to convert event metadata for task failed event", "cause", err)
		} else {
			if !p.exposeErrorDetails && isRemoteAgentFailure(event) {
				stripRedactedResponseMeta(eventMeta)
			}
			meta = eventMeta
		}
	}
	return toTaskFailedUpdateEvent(p.reqCtx, cause, meta, p.exposeErrorDetails)
}

func (p *eventProcessor) updateTerminalActions(event *session.Event) {
	p.terminalActions.Escalate = p.terminalActions.Escalate || event.Actions.Escalate
	if event.Actions.TransferToAgent != "" {
		p.terminalActions.TransferToAgent = event.Actions.TransferToAgent
	}
}

func (p *eventProcessor) convertParts(ctx context.Context, event *session.Event) ([]*a2a.Part, error) {
	if event.Content == nil || len(event.Content.Parts) == 0 {
		return nil, nil
	}
	parts := event.Content.Parts
	if p.partConverter == nil {
		return ToA2AParts(parts, event.LongRunningToolIDs)
	}
	converted := make([]*a2a.Part, 0, len(parts))
	for _, part := range parts {
		cp, err := p.partConverter(ctx, event, part)
		if err != nil {
			return nil, err
		}
		if cp == nil {
			continue
		}
		converted = append(converted, cp)
	}
	return converted, nil
}

const defaultFailedTaskMessage = "agent run failed"

func toTaskFailedUpdateEvent(task a2a.TaskInfoProvider, cause error, meta map[string]any, exposeErrorDetails bool) *a2a.TaskStatusUpdateEvent {
	text := defaultFailedTaskMessage
	if exposeErrorDetails && cause != nil {
		text = cause.Error()
	}
	msgPart := a2a.NewTextPart(text)
	msgPart.Metadata = map[string]any{metadataIsErrMessageKey: true}
	msg := a2a.NewMessageForTask(a2a.MessageRoleAgent, task, msgPart)
	ev := a2a.NewStatusUpdateEvent(task, a2a.TaskStateFailed, msg)
	ev.Metadata = meta
	return ev
}

func errorFromResponse(resp *model.LLMResponse) error {
	if resp.ErrorCode == "" {
		return fmt.Errorf("llm error response: %q", resp.ErrorMessage)
	}
	return fmt.Errorf("llm error response (code %s): %q", resp.ErrorCode, resp.ErrorMessage)
}

// isRemoteAgentFailure reports whether event originated from a remote A2A peer
// rather than a local model backend. Remote A2A converters record task, context,
// or response metadata under the a2a: prefix.
func isRemoteAgentFailure(event *session.Event) bool {
	if event == nil || event.CustomMetadata == nil {
		return false
	}
	for _, key := range []string{customMetaTaskIDKey, customMetaContextIDKey, customMetaResponseKey} {
		if _, ok := event.CustomMetadata[key]; ok {
			return true
		}
	}
	return false
}

// stripRedactedResponseMeta removes the raw downstream A2A response payload
// from adk_custom_metadata when a remote peer event is redacted, deleting the
// adk_custom_metadata container if no other keys remain.
func stripRedactedResponseMeta(meta map[string]any) {
	cm, ok := meta[metadataCustomMetaKey].(map[string]any)
	if !ok {
		return
	}
	delete(cm, customMetaResponseKey)
	if len(cm) == 0 {
		delete(meta, metadataCustomMetaKey)
	}
}

// dropTextParts removes all text parts from parts while preserving non-text
// parts (such as DataPart or FilePart). Used when redacting a remote A2A peer's
// failed status message so unannotated or multi-part peer error text is not
// leaked alongside the redacted status message.
func dropTextParts(parts []*a2a.Part) []*a2a.Part {
	if len(parts) == 0 {
		return parts
	}
	kept := make([]*a2a.Part, 0, len(parts))
	for _, part := range parts {
		if part == nil {
			continue
		}
		if _, ok := part.Content.(a2a.Text); ok {
			continue
		}
		kept = append(kept, part)
	}
	return kept
}
