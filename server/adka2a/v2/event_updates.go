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
	"context"
	"errors"
	"fmt"
	"reflect"

	"github.com/a2aproject/a2a-go/v2/a2a"

	"google.golang.org/adk/v2/session"
)

var (
	errNoEvent     = errors.New("event not provided")
	errNoArtifacts = errors.New("artifact map not provided")
)

var metadataEventIDKey = ToA2AMetaKey("event_id")

// EventToA2AEvents converts one ADK event into the A2A update events a server
// publishes for it: at most one [*a2a.TaskArtifactUpdateEvent] or one
// [*a2a.TaskStatusUpdateEvent], in a slice that is nil when the event gives none.
//
// An event whose content converts to at least one part gives an artifact update
// that carries those parts. The artifact map decides its id and flags, per
// event author:
//
//   - the author has no open artifact: the artifact has a new id and Append is
//     false; when event.Partial is true the id is stored in the map for the
//     author;
//   - the author has an open artifact: the artifact has that id and Append is
//     event.Partial; when event.Partial is false the entry is deleted, so the
//     final chunk replaces the accumulated artifact.
//
// LastChunk is always !event.Partial.
//
// An event that gives no parts and has actions (see below) gives a status
// update in state working whose agent message has no parts. An event with
// neither gives no update; that includes an event that has only an error code.
// This function never returns a terminal status update: the failed update of an
// error event, and the final update of a run, belong to the caller.
//
// The event's metadata is written on the status message, or on the artifact,
// and never on the update: adk_invocation_id, adk_author, adk_event_id,
// adk_branch, adk_citation_metadata, adk_grounding_metadata,
// adk_custom_metadata (without the keys ADK reserves), adk_usage_metadata,
// adk_error_code and adk_actions, each only when the event has a value for it.
// adk_actions holds only escalate, skipSummarization, transferToAgent and
// artifactDelta, each only when set (artifactDelta when it has an entry), and
// is absent when none of them is set. No other field of the event's actions
// is written, so the state delta, requested auth configs (which can carry
// credentials), tool confirmations, agent state and the rest never leave the
// process. The flat keys adk_escalate and adk_transfer_to_agent are written
// next to it, for peers that read only those.
//
// An event has actions when its [session.EventActions] is not the zero value,
// that is, when any field is set, including a field adk_actions does not carry,
// and including a non-nil Actions.StateDelta: an event made with
// [session.NewEvent] has actions, and so gives an action-only update when it
// has no parts. A zero [session.EventActions] has none. An action-only update
// whose only actions are not carried, such as a state delta entry, has no
// adk_actions key. [ToSessionEvent] restores only Escalate and
// SkipSummarization from a peer's adk_actions.
//
// The part converter is the one in [ExecutorConfig.GenAIPartConverter]'s form:
// partConverter may be nil, which converts every part with [ToA2AParts] and the
// event's LongRunningToolIDs. The parts it returns for a part replace it in
// order; a part for which it returns nil or an empty slice is left out. A
// result that holds a nil part fails with "part conversion failed: part <i>:
// part converter returned a nil part at index <j>", where i is the index of
// the event part and j the index in the result.
//
// The message of an action-only update has task and context ids and an empty,
// non-nil Parts slice, so its JSON form is "parts": [] and not null.
//
// task names the task the updates belong to; its zero value leaves both ids
// empty. artifacts must not be nil; it is read and written by this call and
// by nothing else, so a caller that streams one agent run passes the same map
// to every call, in the order of the events, and creates a new one for the
// next run. A call with a map shared between goroutines is a data race. The
// event is not modified. ctx is passed to partConverter.
//
// It returns an error, with artifacts and the event left unchanged, when event
// or artifacts is nil, when partConverter or ToA2AParts fails (the error wraps
// the cause), and when the event's citation, grounding or usage metadata, the
// metadata this function encodes, cannot be encoded. The custom metadata and
// the actions map are copied as they are and cannot fail.
//
// EXPERIMENTAL: EventToA2AEvents is experimental; its API and behavior may change or be removed in a later version.
func EventToA2AEvents(ctx context.Context, event *session.Event, artifacts map[string]a2a.ArtifactID, task a2a.TaskInfo, partConverter GenAIPartConverter) ([]a2a.Event, error) {
	if event == nil {
		return nil, errNoEvent
	}
	if artifacts == nil {
		return nil, errNoArtifacts
	}
	parts, err := convertEventParts(ctx, event, partConverter)
	if err != nil {
		return nil, fmt.Errorf("part conversion failed: %w", err)
	}
	// The metadata is built before the artifact step writes the map, so that a failure leaves the map as it was.
	meta, hasActions, err := eventUpdateMeta(event)
	if err != nil {
		return nil, fmt.Errorf("event metadata conversion failed: %w", err)
	}

	switch {
	case len(parts) > 0:
		maker := artifactMaker{reqCtx: task, lastAgentPartialArtifact: artifacts}
		update, err := maker.transform(event, parts, meta)
		if err != nil {
			return nil, err
		}
		return []a2a.Event{update}, nil
	case hasActions:
		msg := a2a.NewMessageForTask(a2a.MessageRoleAgent, task)
		msg.Parts = a2a.ContentParts{}
		msg.Metadata = meta
		return []a2a.Event{a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, msg)}, nil
	default:
		return nil, nil
	}
}

// eventUpdateMeta returns the event metadata of one event, as [EventToA2AEvents] describes it, and whether
// the event has actions. Its only error is the one toEventMeta returns for a value that cannot be encoded.
func eventUpdateMeta(event *session.Event) (meta map[string]any, hasActions bool, err error) {
	meta, err = toEventMeta(invocationMeta{}, event)
	if err != nil {
		return nil, false, err
	}
	if event.ID != "" {
		meta[metadataEventIDKey] = event.ID
	}
	actions, hasActions := actionsMeta(event.Actions)
	if actions != nil {
		meta[metadataActionsKey] = actions
	}
	return setActionsMeta(meta, event.Actions), hasActions, nil
}

// actionsMeta returns the adk_actions map of actions, which holds only escalate, skipSummarization,
// transferToAgent and artifactDelta, each only when set (m is nil when none is), and whether the event
// has actions: present is true when any field of actions, including one m does not carry, is not its zero
// value. The values are the ones a peer decodes from JSON (artifactDelta versions are float64). It cannot
// fail: it copies four fields and encodes nothing.
func actionsMeta(actions session.EventActions) (m map[string]any, present bool) {
	present = !reflect.ValueOf(actions).IsZero()
	set := func(key string, value any) {
		if m == nil {
			m = make(map[string]any)
		}
		m[key] = value
	}
	if actions.Escalate {
		set("escalate", true)
	}
	if actions.SkipSummarization {
		set("skipSummarization", true)
	}
	if actions.TransferToAgent != "" {
		set("transferToAgent", actions.TransferToAgent)
	}
	if len(actions.ArtifactDelta) > 0 {
		delta := make(map[string]any, len(actions.ArtifactDelta))
		for name, version := range actions.ArtifactDelta {
			delta[name] = float64(version)
		}
		set("artifactDelta", delta)
	}
	return m, present
}
