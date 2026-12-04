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

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

// RunRequest holds the arguments of one [Runner.Run] call, as a [RequestConverter] produces them.
//
// UserID must not be empty. SessionID may be empty, in which case the executor creates a session with a
// generated id and runs in it. Content must not be nil. The zero RunConfig is a valid run config.
// A RunRequest is a plain value; copying it is safe.
//
// EXPERIMENTAL: RunRequest is experimental; its API and behavior may change or be removed in a later version.
type RunRequest struct {
	UserID    string
	SessionID string
	Content   *genai.Content
	RunConfig agent.RunConfig
}

// RequestConverter converts an A2A request into the arguments of the agent run. It replaces the default
// conversion, which [DefaultRequestConverter] exposes.
//
// execCtx is the request as the executor received it, after [BeforeExecuteCallback]; its Message is never
// nil. partConverter is [ExecutorConfig.A2APartConverter] and may be nil. The converter must not modify
// execCtx. It is called once per Execute, before the session is resolved and before any event is
// published, and it may be called concurrently by concurrent requests, so it must be safe for
// concurrent use.
//
// An error, or a RunRequest with an empty UserID or a nil Content, fails the task: the executor publishes
// the Task (when the request starts a new task) and a final failed status update whose only text part is
// the error text, unwrapped, and returns normally. The error text reaches the A2A client, so it must not
// hold data the client may not see. The session is not touched and the runner does not run.
// [ExecutorConfig.AfterExecuteCallback] is not called, because it needs a resolved session.
//
// An error that reports cancellation (ctx.Err() is not nil, or errors.Is(err, context.Canceled)) is
// returned from Execute as it is and nothing is published.
//
// Execute's own request validation and [Executor.Cleanup] do not use the converter: Cleanup resolves
// the session of a canceled task with the default user and session ids.
//
// EXPERIMENTAL: RequestConverter is experimental; its API and behavior may change or be removed in a later version.
type RequestConverter func(ctx context.Context, execCtx *a2asrv.ExecutorContext, partConverter A2APartConverter) (RunRequest, error)

// DefaultRequestConverter returns the converter the executor uses when [ExecutorConfig.RequestConverter] is nil.
// The message becomes content with role "user" whatever its A2A role; the session id is the context id; the
// user id is the name of the authenticated caller on the [a2asrv.CallContext] in ctx, else "A2A_USER_" followed
// by the context id; the run config is base. execCtx and its Message must not be nil. The content holds every
// part the part converter returned, in order. A message that cannot be converted returns
// `a2a message conversion failed: %w` wrapping the part converter's error; a converter result that holds a nil
// part returns `a2a message conversion failed: part <i>: part converter returned a nil part at index <j>`.
// The returned function is safe for concurrent use.
//
// A custom [RequestConverter] that changes only some of the run's arguments can call it and edit its result.
//
// EXPERIMENTAL: DefaultRequestConverter is experimental; its API and behavior may change or be removed in a later version.
func DefaultRequestConverter(base agent.RunConfig) RequestConverter {
	return func(ctx context.Context, execCtx *a2asrv.ExecutorContext, partConverter A2APartConverter) (RunRequest, error) {
		content, err := toGenAIContent(ctx, execCtx.Message, partConverter)
		if err != nil {
			return RunRequest{}, fmt.Errorf("a2a message conversion failed: %w", err)
		}
		// The content is the new user turn of the run, so a message sent with the agent role must not reach the
		// runner as model output.
		content.Role = genai.RoleUser
		userID, sessionID := defaultRunIDs(ctx, execCtx)
		return RunRequest{
			UserID:    userID,
			SessionID: sessionID,
			Content:   content,
			RunConfig: base,
		}, nil
	}
}

// ADKEventConverter converts one ADK event into the A2A events the executor publishes for it, in order.
// It replaces the default conversion to one artifact update. It is called for every event the runner
// yields, including events without content, after the executor removed long-running function calls and
// their responses from a copy of event: event.Content holds only the remaining parts and the
// event the runner yielded is not modified. It is called sequentially, so a converter keeps its
// per-run state in its own variables. An empty result publishes nothing for the event.
//
// Each returned event must be a non-nil [*a2a.TaskStatusUpdateEvent] or [*a2a.TaskArtifactUpdateEvent] for
// the task of the run (the task info passed to the [ADKEventConverterProvider]). The executor checks the whole
// result before it publishes any element of it. A nil element (a nil interface or a nil pointer) fails the
// task with the text "event converter returned a nil event"; any other type, including [*a2a.Message] and
// [*a2a.Task], fails it with "event converter returned an unsupported event". The task and context ids are not
// checked by the executor: the a2a-go server rejects an event of another task. The executor merges the
// invocation metadata into each event's metadata (the invocation keys win) and calls
// [ExecutorConfig.AfterEventCallback] for every [*a2a.TaskArtifactUpdateEvent] in the result. A converter should
// not return a terminal status update: the executor publishes the final status of the run itself.
//
// An error, or an invalid result, fails the task: no more events are converted, the artifact reset of the run
// is published, and the final status is a failed update whose only text part is the error text, unwrapped. The
// error text reaches the A2A client. An error that reports cancellation (ctx.Err() is not nil, or
// errors.Is(err, context.Canceled)) is returned from Execute as it is and nothing more is published.
//
// EXPERIMENTAL: ADKEventConverter is experimental; its API and behavior may change or be removed in a later version.
type ADKEventConverter func(ctx context.Context, event *session.Event) ([]a2a.Event, error)

// ADKEventConverterProvider creates the [ADKEventConverter] of one run. The executor calls it once per
// Execute, after the working status update is published and before the runner runs, with the task of the
// run and [ExecutorConfig.GenAIPartConverter] (nil when unset). It must be safe for concurrent use; the
// converter it returns need not be, and must not be shared between runs. An error fails the task as an
// [ADKEventConverter] error does, with the error text unwrapped. A nil converter with a nil error fails it
// with the text "event converter provider returned no converter". An error that reports cancellation
// (ctx.Err() is not nil, or errors.Is(err, context.Canceled)) is returned from Execute as it is.
//
// EXPERIMENTAL: ADKEventConverterProvider is experimental; its API and behavior may change or be removed in a later version.
type ADKEventConverterProvider func(ctx context.Context, task a2a.TaskInfo, partConverter GenAIPartConverter) (ADKEventConverter, error)

// LegacyEventConverter converts one ADK event into the A2A events the legacy stream publishes for it, replacing
// [LegacyEventToA2AEvents]. The executor calls it once for every event the runner yields, in order, on the
// goroutine that iterates [Executor.Execute], with the event as the runner yielded it (long-running calls
// included) and [ExecutorConfig.GenAIPartConverter], nil when unset. ctx identifies the execution: AppName,
// UserID, the resolved SessionID and RequestContext, whose TaskID and ContextID the events must carry. It must
// be safe for concurrent use when the config is shared; it keeps no per-run state, because it is one function
// for every execution.
//
// Each returned event must be a non-nil [*a2a.TaskStatusUpdateEvent] or [*a2a.TaskArtifactUpdateEvent]; the
// executor checks the whole result before it publishes any element, as it does for [ADKEventConverter]. A nil
// or empty result publishes nothing for the event. Each event passes [ExecutorConfig.AfterEventCallback] (an
// artifact update only) and the [ExecuteInterceptor.AfterEvent] hooks; then every status update the hooks
// return is recorded in the task result and published in state working, and every other event is published
// as returned. The executor adds no metadata.
//
// An error, or an invalid result, ends the run with a failed status update whose only text part is the error
// text and which has no metadata; nothing more is converted and the AfterAgent hooks do not run. An error that
// reports cancellation (ctx.Err() is not nil, or errors.Is(err, context.Canceled)) is returned from Execute and
// nothing more is published.
//
// EXPERIMENTAL: LegacyEventConverter is experimental; its API and behavior may change or be removed in a later version.
type LegacyEventConverter func(ctx InterceptorContext, event *session.Event, partConverter GenAIPartConverter) ([]a2a.Event, error)

var (
	errNoEventConverter      = errors.New("event converter provider returned no converter")
	errNilConvertedEvent     = errors.New("event converter returned a nil event")
	errUnsupportedConversion = errors.New("event converter returned an unsupported event")
)

// verbatimError marks an error whose text the failed status update carries as it is, with no prefix: the error
// of an [ADKEventConverter] or of the check of its result, and the failure of an [ExecuteInterceptor.AfterEvent]
// hook.
type verbatimError struct{ err error }

func (e verbatimError) Error() string { return e.err.Error() }

func (e verbatimError) Unwrap() error { return e.err }

// validateConverterEvents returns nil when every element of events is a non-nil status or artifact update,
// and an error naming the first element that is not. It reads nothing but the types.
func validateConverterEvents(events []a2a.Event) error {
	for _, event := range events {
		switch v := event.(type) {
		case nil:
			return errNilConvertedEvent
		case *a2a.TaskStatusUpdateEvent:
			if v == nil {
				return errNilConvertedEvent
			}
		case *a2a.TaskArtifactUpdateEvent:
			if v == nil {
				return errNilConvertedEvent
			}
		default:
			return errUnsupportedConversion
		}
	}
	return nil
}
