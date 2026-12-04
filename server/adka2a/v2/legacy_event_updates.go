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
	"encoding/json"
	"errors"
	"fmt"
	"maps"

	"github.com/a2aproject/a2a-go/v2/a2a"

	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

// errNoInterceptorContext is the error of a legacy conversion without an execution to convert for.
var errNoInterceptorContext = errors.New("interceptor context not provided")

// LegacyEventToA2AEvents converts one ADK event into at most two status updates for the task of
// ctx.RequestContext(), in this order:
//
//   - when event.ErrorCode is not empty, a failed update whose agent message holds one text part,
//     event.ErrorMessage or "An error occurred during processing" when that is empty, with message metadata
//     adk_error_code;
//   - when the event's content converts to at least one part, an update whose message holds those parts,
//     with role user when event.Author is "user" and agent otherwise. Its state is auth-required when a
//     function-call data part marked adk_is_long_running calls adk_request_credential, else input-required
//     when any function-call data part is so marked, else working. A function call whose id is in
//     event.LongRunningToolIDs is marked, whichever part converter produced it.
//
// An event with an error message and no error code gives no failed update. An event with neither an error
// code nor converted parts gives a nil slice and a nil error. Partial events convert like any other.
//
// Every update carries the same metadata: adk_app_name (ctx.AppName()), adk_user_id (ctx.UserID()),
// adk_session_id (ctx.SessionID()), adk_invocation_id, adk_author and adk_event_id (each written, also when
// empty), and, each only when set: adk_branch, adk_grounding_metadata and adk_usage_metadata (JSON objects),
// adk_custom_metadata (the event's custom metadata without the keys ADK reserves, encoded as a JSON string),
// adk_error_code, and adk_actions, which holds only escalate, skipSummarization, transferToAgent and
// artifactDelta, as [EventToA2AEvents] writes it.
//
// partConverter converts each content part as [LegacyEventToMessage] describes; nil converts with [ToA2APart].
// The event is not modified. It returns an error, and no update, when event is nil, when ctx or
// ctx.RequestContext() is nil (checked before anything is converted), when the part conversion fails (wrapping
// the cause), and when the grounding, usage or custom metadata cannot be encoded. Safe for concurrent use when
// partConverter is.
//
// EXPERIMENTAL: LegacyEventToA2AEvents is experimental; its API and behavior may change or be removed in a later version.
func LegacyEventToA2AEvents(ctx InterceptorContext, event *session.Event, partConverter GenAIPartConverter) ([]a2a.Event, error) {
	if event == nil {
		return nil, errNoEvent
	}
	if ctx == nil || ctx.RequestContext() == nil {
		return nil, errNoInterceptorContext
	}
	meta, err := legacyEventMeta(ctx, event)
	if err != nil {
		return nil, fmt.Errorf("event metadata conversion failed: %w", err)
	}
	task := ctx.RequestContext()
	var events []a2a.Event
	if event.ErrorCode != "" {
		failed := legacyFailedUpdate(task, errorFromResponse(&event.LLMResponse).Error(), maps.Clone(meta))
		failed.Status.Message.Metadata = map[string]any{metadataErrorCodeKey: event.ErrorCode}
		events = append(events, failed)
	}
	role := a2a.MessageRoleAgent
	if event.Author == "user" {
		role = a2a.MessageRoleUser
	}
	msg, err := LegacyEventToMessage(ctx, event, role, partConverter)
	if err != nil {
		return nil, err
	}
	if msg != nil {
		update := a2a.NewStatusUpdateEvent(task, pausedStateOf(msg.Parts), msg)
		update.Metadata = maps.Clone(meta)
		events = append(events, update)
	}
	return events, nil
}

// legacyEventMeta returns the metadata [LegacyEventToA2AEvents] writes on each update of event: the invocation
// keys of ctx, the event's identity, and its optional fields. Its error is an encoding failure of the grounding,
// usage or custom metadata.
func legacyEventMeta(ctx InterceptorContext, event *session.Event) (map[string]any, error) {
	meta := map[string]any{
		ToA2AMetaKey("app_name"):      ctx.AppName(),
		ToA2AMetaKey("user_id"):       ctx.UserID(),
		ToA2AMetaKey("session_id"):    ctx.SessionID(),
		ToA2AMetaKey("invocation_id"): event.InvocationID,
		ToA2AMetaKey("author"):        event.Author,
		metadataEventIDKey:            event.ID,
	}
	if event.Branch != "" {
		meta[ToA2AMetaKey("branch")] = event.Branch
	}
	if err := addMeta(meta, metadataGroundingKey, event.GroundingMetadata); err != nil {
		return nil, err
	}
	if err := addMeta(meta, metadataUsageKey, event.UsageMetadata); err != nil {
		return nil, err
	}
	if custom := withoutInternalCustomMetadata(event.CustomMetadata); custom != nil {
		encoded, err := json.Marshal(custom)
		if err != nil {
			return nil, err
		}
		meta[metadataCustomMetaKey] = string(encoded)
	}
	if event.ErrorCode != "" {
		meta[metadataErrorCodeKey] = event.ErrorCode
	}
	if actions, _ := actionsMeta(event.Actions); actions != nil {
		meta[metadataActionsKey] = actions
	}
	return meta, nil
}

// pausedStateOf returns the state of a legacy update whose message holds parts: auth-required when a
// function-call data part marked adk_is_long_running calls adk_request_credential, else input-required when any
// function-call data part is so marked, else working.
func pausedStateOf(parts []*a2a.Part) a2a.TaskState {
	state := a2a.TaskStateWorking
	for _, part := range parts {
		data, ok := functionCallData(part)
		if !ok || part.Meta()[a2aDataPartMetaLongRunningKey] != true {
			continue
		}
		if data["name"] == toolauth.RequestCredentialFunctionCallName {
			return a2a.TaskStateAuthRequired
		}
		state = a2a.TaskStateInputRequired
	}
	return state
}
