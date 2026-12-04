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
	"maps"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
)

// ADKExtensionURI identifies the ADK A2A integration extension.
//
// [Executor] writes it as a metadata key on every task, task status update and
// task artifact update of its new stream, which by default it runs only for a
// request that lists this extension (see [StreamMode]); its legacy stream
// writes no such key. The key tells a client that the payload follows ADK
// conventions:
// content is spread across task artifacts and the status message, with
// long-running function calls carried by the latter.
//
// The value under the key is an object,
// map[string]any{"adk_agent_executor_v2": true}, that marks the event as
// written by [Executor]. A client tells an ADK server from another peer by the
// truthiness of the value (a non-empty object is true) and must not compare it
// with the boolean true. The executor builds a new object for every event it
// writes the key on. It writes the key on a converted artifact update before
// [ExecutorConfig.AfterEventCallback] and the after-event hooks run, and
// publishes the update as they leave it, so a callback or hook that replaces
// the metadata removes the key; an event that an after-event hook returns is
// published as the hook built it.
//
// A client that does not find the key may assume artifacts hold the whole
// response, and then misses the long-running function call of an
// input-required task. See https://github.com/google/adk-go/issues/913.
// [LegacyResponseToSessionEvent] converts a response without the key that way:
// it reads no task, message or update metadata, prefers the task's artifacts to
// the status message, marks a failed task or status update with error code
// A2A_TASK_FAILED, and gives an input-required task with content and no
// long-running call a synthetic mock_function_call_for_required_user_input.
//
// The key is metadata rather than an [a2asrv.Extensions.Activate] call because
// activation is reported through the A2A-Extensions response header, which a
// client may ignore. Declaring the extension in an
// [a2a.AgentCard] is not a substitute either: the card describes an agent
// before a request, and clients pick how to read a response from the response
// itself.
const ADKExtensionURI = "https://google.github.io/adk-docs/a2a/a2a-extension/"

var adkExtension = &a2a.AgentExtension{URI: ADKExtensionURI}

// executorMarkerKey is the name of the entry of the [ADKExtensionURI] value
// that marks an event of [Executor].
var executorMarkerKey = ToA2AMetaKey("agent_executor_v2")

// extensionRequested reports whether the request of the call context in ctx
// lists [ADKExtensionURI] among its requested extensions. It is false when ctx
// has no call context.
func extensionRequested(ctx context.Context) bool {
	extensions, ok := a2asrv.ExtensionsFrom(ctx)
	return ok && extensions.Requested(adkExtension)
}

// activateExtension activates [ADKExtensionURI] on the call context in ctx when
// the client requested it, so that a transport reports it as activated. It does
// nothing when ctx has no call context or the extension was not requested.
func activateExtension(ctx context.Context) {
	if !extensionRequested(ctx) {
		return
	}
	extensions, _ := a2asrv.ExtensionsFrom(ctx)
	extensions.Activate(adkExtension)
}

// addADKExtensionMeta adds [ADKExtensionURI] to the metadata of a task, a task
// status update or a task artifact update, the events of the new stream. It
// leaves other events and nil events unchanged.
func addADKExtensionMeta(event a2a.Event) {
	switch v := event.(type) {
	case *a2a.Task:
		if v != nil {
			v.Metadata = metaWithADKExtension(v.Metadata)
		}
	case *a2a.TaskStatusUpdateEvent:
		if v != nil {
			v.Metadata = metaWithADKExtension(v.Metadata)
		}
	case *a2a.TaskArtifactUpdateEvent:
		if v != nil {
			v.Metadata = metaWithADKExtension(v.Metadata)
		}
	}
}

// metaWithADKExtension returns a copy of meta holding [ADKExtensionURI] with a
// new value object.
//
// The copy keeps the key from becoming visible through a metadata map shared
// with other events, such as the per-invocation metadata every artifact update
// clones.
func metaWithADKExtension(meta map[string]any) map[string]any {
	result := make(map[string]any, len(meta)+1)
	maps.Copy(result, meta)
	result[ADKExtensionURI] = map[string]any{executorMarkerKey: true} // a new map on every call
	return result
}

// withADKExtensionMeta decorates yield to add [ADKExtensionURI] to the metadata
// of every event passing through it. Decorating the sink rather than each event
// source keeps the guarantee in one place, and applies it after user callbacks
// have had a chance to replace event metadata.
func withADKExtensionMeta(yield func(a2a.Event, error) bool) func(a2a.Event, error) bool {
	return func(event a2a.Event, err error) bool {
		addADKExtensionMeta(event)
		return yield(event, err)
	}
}
