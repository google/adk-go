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
	"iter"
	"maps"
	"slices"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/log"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/server/adka2a/internal/cancelqueue"
	"google.golang.org/adk/v2/session"
)

// executeLegacy yields the legacy stream of one execution, as [Executor.Execute] describes it.
func (e *Executor) executeLegacy(ctx context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		if err := requireRequest(execCtx); err != nil {
			yield(nil, err)
			return
		}
		// The new variable keeps the caller's pointer out of reach, so every step below reads the hooks' request.
		execCtx, err := runBeforeAgent(ctx, e.config.ExecuteInterceptors, execCtx)
		if err == nil {
			err = requireRequest(execCtx)
		}
		if err != nil {
			yield(nil, err)
			return
		}
		executorPlugin, err := newExecutorPlugin()
		if err != nil {
			yield(nil, fmt.Errorf("failed to create a2a-executor plugin: %w", err))
			return
		}

		// The client learns the task from the submitted Task, so every later event is built for these ids.
		task := a2a.TaskInfo{TaskID: execCtx.TaskID, ContextID: execCtx.ContextID}
		execQueue, hasExecQueue := cancelqueue.FromContext(ctx)
		activeRun, err := e.activeTasks.start(task.TaskID, execQueue, hasExecQueue)
		if err != nil {
			yield(nil, err)
			return
		}
		defer e.activeTasks.finish(activeRun)

		if execCtx.StoredTask == nil && !yield(a2a.NewSubmittedTask(task, execCtx.Message), nil) {
			return
		}
		// failed publishes a failure that happens before the session is resolved, when there is no ExecutorContext
		// for AfterExecuteCallback yet.
		failed := func(err error) {
			if isCancellation(ctx, err) {
				yield(nil, err)
				return
			}
			yield(e.makeLegacyFailedUpdate(ctx, task, err), nil)
		}

		cfg, r, err := e.config.RunnerProvider(ctx, execCtx, executorPlugin.plugin)
		if err != nil {
			failed(err)
			return
		}
		if callback := e.config.BeforeExecuteCallback; callback != nil {
			callbackCtx, err := callback(ctx, execCtx)
			if err == nil && callbackCtx == nil {
				err = errors.New("callback returned nil context")
			}
			if err != nil {
				failed(fmt.Errorf("before execute: %w", err))
				return
			}
			ctx = callbackCtx
		}
		if err := requireAnnouncedTask(execCtx, task); err != nil {
			failed(err)
			return
		}
		run, _, err := e.convertRequest(ctx, execCtx)
		if err != nil {
			failed(err)
			return
		}

		meta := newInvocationMeta(cfg, execCtx, run.UserID, run.SessionID)
		sessionID, err := e.resolveSession(ctx, cfg, run.UserID, run.SessionID)
		if err != nil {
			if isCancellation(ctx, err) {
				yield(nil, err)
				return
			}
			e.writeFinalTaskStatus(newExecutorContext(ctx, meta, executorPlugin, run.Content), yield, nil, e.makeLegacyFailedUpdate(ctx, task, err), err)
			return
		}
		meta.sessionID = sessionID
		meta.eventMeta[ToA2AMetaKey("session_id")] = sessionID

		if execCtx.StoredTask != nil {
			reply, err := HandleInputRequired(execCtx, run.Content)
			if err != nil {
				yield(nil, err)
				return
			}
			if reply != nil {
				reply.Metadata = maps.Clone(meta.eventMeta)
				yield(reply, nil)
				return
			}
		}

		working := a2a.NewStatusUpdateEvent(task, a2a.TaskStateWorking, nil)
		working.Metadata = maps.Clone(meta.eventMeta)
		if !yield(working, nil) {
			return
		}
		e.processLegacy(newExecutorContext(ctx, meta, executorPlugin, run.Content), task, r, run.RunConfig, activeRun, yield)
	}
}

// processLegacy runs the agent and yields the legacy stream from the first converted event to the final status
// update. Every failure is published as a legacy failure update that passes AfterExecuteCallback, except a
// cancellation, which is yielded as an error.
func (e *Executor) processLegacy(ctx InterceptorContext, task a2a.TaskInfo, r Runner, runConfig agent.RunConfig, activeRun *activeTaskRun, yield func(a2a.Event, error) bool) {
	failed := func(err error) {
		if isCancellation(ctx, err) {
			yield(nil, err)
			return
		}
		e.writeFinalTaskStatus(ctx, yield, nil, e.makeLegacyFailedUpdate(ctx, task, err), err)
	}
	convert := e.config.LegacyEventConverter
	if convert == nil {
		convert = LegacyEventToA2AEvents
	}

	result := newTaskResultAggregator()
	var tracker errorRecoveryTracker
	var last *session.Event
	var aborted bool
	runErr, stopped := consumeRunnerWithAbort(ctx, r, ctx.UserID(), ctx.SessionID(), ctx.UserContent(), runConfig, activeRun, func(adkEvent *session.Event) bool {
		if adkEvent == nil {
			return true
		}
		last = adkEvent
		if isAbortEvent(adkEvent) {
			aborted = true
		}
		tracker.observe(adkEvent)
		var source *session.Event
		if hasError(adkEvent) {
			source = adkEvent
		}
		events, err := convert(ctx, adkEvent, e.config.GenAIPartConverter)
		if err == nil {
			err = validateConverterEvents(events)
		}
		if err != nil {
			failed(err)
			return false
		}
		for _, event := range events {
			if artifact, ok := event.(*a2a.TaskArtifactUpdateEvent); ok && e.config.AfterEventCallback != nil {
				if err := e.config.AfterEventCallback(ctx, adkEvent, artifact); err != nil {
					failed(err)
					return false
				}
			}
			chain, err := runAfterEvent(ctx, e.config.ExecuteInterceptors, event, adkEvent)
			if err != nil {
				failed(err)
				return false
			}
			for _, published := range chain {
				if update, ok := published.(*a2a.TaskStatusUpdateEvent); ok {
					result.record(update, source)
				}
				if !yield(published, nil) {
					return false
				}
			}
		}
		return true
	})
	if stopped {
		return
	}
	if runErr != nil {
		if isCancellation(ctx, runErr) {
			yield(nil, runErr)
			return
		}
		e.writeFinalTaskStatus(ctx, yield, nil, e.makeLegacyFailedUpdate(ctx, task, fmt.Errorf("agent run failed: %v", runErr)), runErr)
		return
	}

	if activeRun.isAborted() {
		aborted = true
	}
	result.dropRecovered(&tracker)
	finalMeta := legacyFinalMeta(ctx, last)
	artifact, final, finalCause := result.finalEvents(task, finalMeta, aborted)
	// The artifact is published before the AfterAgent hooks run and never passes them.
	if artifact != nil && !yield(artifact, nil) {
		return
	}
	final, err := runAfterAgent(ctx, e.config.ExecuteInterceptors, final)
	if err != nil {
		failed(err)
		return
	}
	if e.writeFinalTaskStatus(ctx, yield, nil, final, finalCause) && final.Status.State == a2a.TaskStateCanceled {
		activeRun.markTerminalCancelEmitted()
	}
}

// legacyFinalMeta returns the metadata of the final events of the legacy stream: the invocation keys of ctx and,
// when the runner yielded an event, the invocation id, author and id of the last one, empty values included.
func legacyFinalMeta(ctx InterceptorContext, last *session.Event) map[string]any {
	meta := map[string]any{
		ToA2AMetaKey("app_name"):   ctx.AppName(),
		ToA2AMetaKey("user_id"):    ctx.UserID(),
		ToA2AMetaKey("session_id"): ctx.SessionID(),
	}
	if last != nil {
		meta[ToA2AMetaKey("invocation_id")] = last.InvocationID
		meta[ToA2AMetaKey("author")] = last.Author
		meta[metadataEventIDKey] = last.ID
	}
	return meta
}

// isCanceledStatusEvent reports whether update carries a task cancellation:
// either [a2a.TaskStateCanceled] directly, or [a2a.TaskStateFailed] whose
// event or status message metadata carries adk_error_code equal to
// "INVOCATION_ABORTED".
func isCanceledStatusEvent(update *a2a.TaskStatusUpdateEvent) bool {
	if update.Status.State == a2a.TaskStateCanceled {
		return true
	}
	if update.Status.State != a2a.TaskStateFailed {
		return false
	}
	if update.Metadata[metadataErrorCodeKey] == invocationAbortedErrorCode {
		return true
	}
	return update.Status.Message != nil && update.Status.Message.Metadata[metadataErrorCodeKey] == invocationAbortedErrorCode
}

// taskResultAggregator keeps the task result of one legacy execution: the failed status updates recorded so far,
// and apart from them the state of the highest priority among the other updates, ordered canceled > failed >
// auth-required > input-required > working, with the message of the update that set it. Whenever state is
// canceled, failures is empty and subsequent non-canceled updates do not alter state or message. It starts in
// working. It is not safe for concurrent use; each execution has its own.
type taskResultAggregator struct {
	state    a2a.TaskState // working, auth-required, input-required or canceled
	message  *a2a.Message  // message of the update that set state
	failures []legacyFailure
}

// legacyFailure is the message of a failed status update and the ADK error event it reports, or nil when the
// update was published for an event that is not an error event.
type legacyFailure struct {
	message *a2a.Message
	source  *session.Event
}

func newTaskResultAggregator() *taskResultAggregator {
	return &taskResultAggregator{state: a2a.TaskStateWorking}
}

// record updates the task result from update and rewrites update's state to working, so that no intermediate
// update ends the execution. source is the ADK event update was converted from when that event is an error event,
// else nil. A canceled update replaces state and message and clears recorded failures; once canceled, later
// non-canceled updates are ignored. A failed update is kept as a failure with source. An auth-required update
// replaces state and message; an input-required update does so unless the state is auth-required; while the state
// is working, an update of any other state replaces the message.
func (a *taskResultAggregator) record(update *a2a.TaskStatusUpdateEvent, source *session.Event) {
	switch state := update.Status.State; {
	case isCanceledStatusEvent(update):
		a.state, a.message = a2a.TaskStateCanceled, update.Status.Message
		a.failures = nil
	case a.state == a2a.TaskStateCanceled:
		// Canceled outranks every other state; keep the recorded message.
	case state == a2a.TaskStateFailed:
		a.failures = append(a.failures, legacyFailure{message: update.Status.Message, source: source})
	case state == a2a.TaskStateAuthRequired:
		a.state, a.message = state, update.Status.Message
	case state == a2a.TaskStateInputRequired && a.state != a2a.TaskStateAuthRequired:
		a.state, a.message = state, update.Status.Message
	case a.state == a2a.TaskStateWorking:
		a.message = update.Status.Message
	}
	update.Status.State = a2a.TaskStateWorking
}

// dropRecovered removes every failure whose source is a recovered error; failures with a nil source stay.
func (a *taskResultAggregator) dropRecovered(tracker *errorRecoveryTracker) {
	a.failures = slices.DeleteFunc(a.failures, func(f legacyFailure) bool {
		return f.source != nil && !tracker.isUnresolved(f.source)
	})
}

// finalEvents returns the final events of the legacy stream for task, each with its own copy of meta. When
// aborted is true, it gives no artifact and a canceled update carrying the recorded message only if the
// aggregator reached canceled. Otherwise, while a failure is kept, it gives no artifact and a failed update with
// the message of the last failure. Otherwise a working result whose message has parts gives an artifact holding
// those parts and a completed update without a message, and any other result gives no artifact and an update in
// the recorded state with the recorded message, working becoming completed and auth-required becoming
// input-required, the only paused state that ends an execution behind an a2a-go v2 server.
func (a *taskResultAggregator) finalEvents(task a2a.TaskInfo, meta map[string]any, aborted bool) (*a2a.TaskArtifactUpdateEvent, *a2a.TaskStatusUpdateEvent, error) {
	if aborted {
		var msg *a2a.Message
		if a.state == a2a.TaskStateCanceled {
			msg = a.message
		}
		final := a2a.NewStatusUpdateEvent(task, a2a.TaskStateCanceled, msg)
		final.Metadata = maps.Clone(meta)
		return nil, final, nil
	}
	if len(a.failures) > 0 {
		lastFailure := a.failures[len(a.failures)-1]
		final := a2a.NewStatusUpdateEvent(task, a2a.TaskStateFailed, lastFailure.message)
		final.Metadata = maps.Clone(meta)
		var cause error
		if lastFailure.source != nil {
			cause = errorFromResponse(&lastFailure.source.LLMResponse)
		} else if lastFailure.message != nil && len(lastFailure.message.Parts) > 0 {
			cause = errors.New(lastFailure.message.Parts[0].Text())
		} else {
			cause = errDefaultErrorMessage
		}
		return nil, final, cause
	}
	if a.state == a2a.TaskStateWorking && a.message != nil && len(a.message.Parts) > 0 {
		artifact := &a2a.TaskArtifactUpdateEvent{
			TaskID:    task.TaskID,
			ContextID: task.ContextID,
			LastChunk: true,
			Artifact:  &a2a.Artifact{ID: a2a.NewArtifactID(), Parts: slices.Clone(a.message.Parts)},
			Metadata:  maps.Clone(meta),
		}
		final := a2a.NewStatusUpdateEvent(task, a2a.TaskStateCompleted, nil)
		final.Metadata = maps.Clone(meta)
		return artifact, final, nil
	}
	state := a.state
	switch state {
	case a2a.TaskStateWorking:
		state = a2a.TaskStateCompleted
	case a2a.TaskStateAuthRequired:
		state = a2a.TaskStateInputRequired
	}
	final := a2a.NewStatusUpdateEvent(task, state, a.message)
	final.Metadata = maps.Clone(meta)
	return nil, final, nil
}

// requireAnnouncedTask returns the error requireRequest returns for execCtx, or an error when execCtx no longer
// names the task the stream announced.
func requireAnnouncedTask(execCtx *a2asrv.ExecutorContext, task a2a.TaskInfo) error {
	if err := requireRequest(execCtx); err != nil {
		return err
	}
	switch {
	case execCtx.TaskID != task.TaskID:
		return errors.New("task ID changed by before execute callback")
	case execCtx.ContextID != task.ContextID:
		return errors.New("context ID changed by before execute callback")
	}
	return nil
}

func (e *Executor) makeLegacyFailedUpdate(ctx context.Context, task a2a.TaskInfoProvider, cause error) *a2a.TaskStatusUpdateEvent {
	text := defaultFailedTaskMessage
	if e.config.ExposeErrorDetails && cause != nil {
		text = cause.Error()
	} else {
		log.Warn(ctx, defaultFailedTaskMessage, "error", cause)
	}
	return legacyFailedUpdate(task, text, nil)
}

// legacyFailedUpdate returns a failed status update for task with eventMeta as its metadata, whose agent message
// holds one text part, text, and no task or context id.
func legacyFailedUpdate(task a2a.TaskInfoProvider, text string, eventMeta map[string]any) *a2a.TaskStatusUpdateEvent {
	update := a2a.NewStatusUpdateEvent(task, a2a.TaskStateFailed, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart(text)))
	update.Metadata = eventMeta
	return update
}
