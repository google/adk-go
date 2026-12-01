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

// Package adka2a allows exposing ADK agents via A2A.
//
// NewExecutor returns an a2a-go AgentExecutor. To serve it over HTTP, wrap it
// with a2a-go's request handler and transport-specific HTTP handler, such as
// [a2asrv.NewHandler] and [a2asrv.NewJSONRPCHandler].
//
// The executor yields one of two streams per request, chosen by
// [ExecutorConfig.Stream]. By default a request that lists [ADKExtensionURI]
// among its requested extensions gets the new stream: one artifact update per
// ADK event and one final status update, with ADKExtensionURI on the Task,
// every status update and every artifact update. Any other request gets the
// legacy stream: one working status update per ADK event, converted by
// [LegacyEventToA2AEvents] or by [ExecutorConfig.LegacyEventConverter], and at
// the end one artifact holding the last working message followed by a
// completed update, or one final update in the highest-priority state reached.
// Set [ExecutorConfig.Stream] to [StreamNew] to give every request the new
// stream.
//
// [EventToA2AEvents] converts the ADK events of one agent run, one at a time,
// to the A2A artifact and status update events a server publishes for them,
// with a per-author artifact stream. Set it as the new stream's conversion with
// [ExecutorConfig.ADKEventConverterProvider], or call it directly.
//
// [ExecutorConfig.ExecuteInterceptors] lets an application observe and change an execution at three points.
// [ExecuteInterceptor.BeforeAgent] receives the A2A request before the runner is resolved and returns the request the
// run continues with. [ExecuteInterceptor.AfterEvent] receives each A2A event the executor converts from an ADK event
// and returns the events to publish in its place: none, one or several. [ExecuteInterceptor.AfterAgent] receives the
// final status update of a run that ended normally and returns the update to publish. An event a hook returns is
// published as the hook built it. [NewIncludeArtifactsInA2AEventInterceptor] is a bundled interceptor whose AfterEvent
// hook loads artifacts from [InterceptorContext.ArtifactService] (populated from [RunnerConfig.ArtifactService]) and
// appends them as [a2a.TaskArtifactUpdateEvent] values.
//
// Two conversions turn what a remote A2A peer sends into session events. A
// response whose metadata carries [ADKExtensionURI] comes from an ADK server
// and is converted by [ToSessionEventWithParts], which restores the actions
// and metadata the server wrote and records nothing for an item without
// content. [ToSessionEventAuthoredBy] converts as [ToSessionEventWithParts]
// does, but authors the event by a name the caller gives, "user" included,
// instead of by the invocation context's agent. Any other response is
// converted by the legacy rules:
// [LegacyResponseToSessionEvent] for one response item, and
// [LegacyMessageToSessionEvent] and [LegacyTaskToSessionEvent] for a message or
// a task. They read no metadata of the A2A object, always return an event for
// a task or message, show the parts of every artifact of a task in order, and
// mark a failed task or status update with error code A2A_TASK_FAILED and an
// error message.
// [LegacyEventToMessage] converts the other way by the same rules: one event
// to one message with role and parts only.
//
// [NewAgentCardBuilder] builds an [a2a.AgentCard] from an agent tree, including
// skills for tools returned by toolsets and optional skill security requirements.
//
// [a2asrv.NewHandler]: https://pkg.go.dev/github.com/a2aproject/a2a-go/v2/a2asrv#NewHandler
// [a2asrv.NewJSONRPCHandler]: https://pkg.go.dev/github.com/a2aproject/a2a-go/v2/a2asrv#NewJSONRPCHandler
package adka2a
