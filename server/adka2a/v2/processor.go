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

	"google.golang.org/adk/v2/internal/a2ainternal"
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

	// failedDetailsRedacted controls whether to warn when the stored failure becomes final.
	failedDetailsRedacted bool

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

	resp := &event.LLMResponse
	provenance := a2ainternal.FailureFor(ctx, event)
	failed := hasFailure(event) || provenance != nil
	redact := failed && !p.exposeErrorDetails && (provenance != nil || hasRemoteMetadata(event))

	var eventMeta map[string]any
	var err error
	if redact {
		eventMeta = redactedFailureMeta(p.meta, event)
		event = redactedFailureView(event, provenance)
	} else {
		eventMeta, err = toEventMeta(p.meta, event)
		if err != nil {
			return nil, err
		}
		event, err = p.inputRequiredProcessor.process(ctx, event)
		if err != nil {
			return nil, fmt.Errorf("input required processing failed: %w", err)
		}
	}

	parts, err := p.convertParts(ctx, event, redact, provenance)
	if err != nil {
		return nil, err
	}

	if failed && p.failedEvent == nil {
		// TODO(yarolegovich): consider merging responses if multiple errors can be produced during an invocation
		// Clone metadata so dispatching the terminal event cannot modify the artifact metadata.
		terminalEventMeta := maps.Clone(eventMeta)
		p.failedCause = errorFromResponse(resp)
		p.failedDetailsRedacted = redact
		// Match adk-python's local model error handling (from_adk_event.py:127-132).
		// Relayed failures honor the exposure setting because peer error text crosses a trust boundary.
		p.failedEvent = toTaskFailedUpdateEvent(p.reqCtx, p.failedCause, terminalEventMeta, !redact)
		p.failedEvent.Status.Message.Parts = append(p.failedEvent.Status.Message.Parts, parts...)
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
		relay := a2ainternal.FailureFor(ctx, event) != nil || (hasFailure(event) && hasRemoteMetadata(event))
		if relay && !p.exposeErrorDetails {
			meta = redactedFailureMeta(p.meta, event)
		} else if eventMeta, err := toEventMeta(p.meta, event); err != nil {
			log.Warn(ctx, "failed to convert event metadata for task failed event", "cause", err)
		} else {
			meta = eventMeta
		}
	}
	return toTaskFailedUpdateEvent(p.reqCtx, cause, meta, p.exposeErrorDetails)
}

func hasRemoteMetadata(event *session.Event) bool {
	// Application-produced events can carry the local correlation metadata
	// without using the protocol converters. Their parts are unclassified.
	taskID, _ := GetA2ATaskInfo(event)
	_, hasResponse := event.CustomMetadata[ToADKMetaKey("response")]
	return taskID != "" || hasResponse
}

func redactedFailureMeta(meta invocationMeta, event *session.Event) map[string]any {
	// Keep local correlation data. Do not attempt to scrub arbitrary peer-
	// provided metadata, which may also contain failure details.
	result := baseEventMeta(meta, event)
	if taskMeta := ToCustomMetadata(GetA2ATaskInfo(event)); taskMeta != nil {
		result[metadataCustomMetaKey] = taskMeta
	}
	return result
}

func redactedFailureView(event *session.Event, provenance *a2ainternal.Failure) *session.Event {
	out := *event
	out.ErrorCode, out.ErrorMessage = "", ""
	out.CustomMetadata = ToCustomMetadata(GetA2ATaskInfo(event))
	out.CitationMetadata, out.GroundingMetadata, out.UsageMetadata = nil, nil, nil
	out.Content = nil
	if event.Content == nil || provenance == nil {
		return &out
	}
	content := *event.Content
	content.Parts = nil
	for _, part := range event.Content.Parts {
		if provenance.ArtifactParts[part] || provenance.StructuredParts[part] {
			content.Parts = append(content.Parts, part)
		}
	}
	out.Content = &content
	return &out
}

func (p *eventProcessor) updateTerminalActions(event *session.Event) {
	p.terminalActions.Escalate = p.terminalActions.Escalate || event.Actions.Escalate
	if event.Actions.TransferToAgent != "" {
		p.terminalActions.TransferToAgent = event.Actions.TransferToAgent
	}
}

func (p *eventProcessor) convertParts(ctx context.Context, event *session.Event, redacted bool, provenance *a2ainternal.Failure) ([]*a2a.Part, error) {
	if event.Content == nil || len(event.Content.Parts) == 0 {
		return nil, nil
	}
	parts := event.Content.Parts
	if !redacted && p.partConverter == nil {
		return ToA2AParts(parts, event.LongRunningToolIDs)
	}
	converted := make([]*a2a.Part, 0, len(parts))
	for _, part := range parts {
		var cp *a2a.Part
		var err error
		if p.partConverter == nil {
			cp, err = ToA2APart(part, event.LongRunningToolIDs)
		} else {
			cp, err = p.partConverter(ctx, event, part)
		}
		if err != nil {
			return nil, err
		}
		if cp == nil {
			continue
		}
		if redacted && !provenance.ArtifactParts[part] && cp.Data() == nil {
			// Status details authorized as structured data must remain data
			// after the outgoing converter.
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
		msg := resp.ErrorMessage
		if msg == "" {
			msg = "a2a task failed"
		}
		return fmt.Errorf("llm error response: %q", msg)
	}
	return fmt.Errorf("llm error response (code %s): %q", resp.ErrorCode, resp.ErrorMessage)
}
