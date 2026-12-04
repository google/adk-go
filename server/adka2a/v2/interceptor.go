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
	"slices"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"

	"google.golang.org/adk/v2/session"
)

// ExecuteInterceptor bundles the hooks one interceptor runs in the three phases of an execution of [Executor]:
// before the runner is resolved, once per converted A2A event, and once on the final status update of a run that
// ended normally. Every hook is optional, and a phase skips an interceptor whose hook for it is nil, so the zero
// value does nothing.
//
// [ExecutorConfig.ExecuteInterceptors] orders the interceptors: BeforeAgent and AfterEvent hooks run first to last,
// AfterAgent hooks last to first, so the interceptor listed first is the outermost. The hooks of one execution run
// one at a time on the goroutine that iterates the sequence [Executor.Execute] returns, but the same hook may run in
// several executions at once, so an ExecuteInterceptor is safe for concurrent use only if its hooks are. The executor
// does not recover a panic in a hook.
type ExecuteInterceptor struct {
	// BeforeAgent runs once per execution, after the executor checked the request and the stream mode and, on the
	// new stream, activated [ADKExtensionURI], and before the runner provider, the request converter and the first
	// event. ctx is the context of the
	// execution. reqCtx is the request as the previous BeforeAgent hook returned it, or as the caller passed it for
	// the first hook; it is never nil and has a message, a task ID and a context ID.
	//
	// The hook returns the request the execution continues with: from then on the executor, the runner provider,
	// [ExecutorConfig.BeforeExecuteCallback], the request converter and [InterceptorContext.RequestContext] read
	// only the returned value. A hook that changes nothing returns reqCtx. It must not write through reqCtx, which
	// is the caller's, and must not modify its StoredTask; a hook that changes a field returns a shallow copy:
	//
	//	c := *reqCtx
	//	c.TaskID = "other"
	//	return &c, nil
	//
	// A non-nil error, or a nil request context with a nil error, ends the execution: [Executor.Execute] yields one
	// error, "before agent interceptor <index>: " followed by the hook's error or by "returned a nil request
	// context", which wraps the hook's error, and publishes no event. The later hooks do not run. After the last
	// hook the executor checks the request again, and a missing message, task ID or context ID yields the error of
	// the first check. An a2a-go server rejects events whose task or context ID differ from the task's, so a hook
	// that replaces either ID makes the execution fail behind such a server.
	BeforeAgent func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error)

	// AfterEvent runs for each A2A event the executor converts from an ADK event. On the new stream that is the
	// default artifact update or an element of an [ADKEventConverter] result, after the executor set the invocation
	// metadata on it (adk_app_name, adk_user_id and adk_session_id), set [ADKExtensionURI] on the event, and
	// ran [ExecutorConfig.AfterEventCallback]. On the legacy stream it is an element of the
	// [ExecutorConfig.LegacyEventConverter] result as the converter returned it, after AfterEventCallback; the
	// executor then records each status update the hooks return in the task result and publishes it in state
	// working. The Task, the working update, the reply to an unanswered continuation, the partial-artifact reset,
	// the final artifact of the legacy stream and the final status update are not converted events and never reach
	// it.
	//
	// The events that stand for one converted event form a chain that starts with that event. Each AfterEvent hook
	// is called once per element of the chain, and the events it returns, concatenated, form the chain the next hook
	// sees, so event is the converted event for the first hook and whatever an earlier hook returned for a later
	// one, which may be of another kind. Returning []a2a.Event{event} passes the event on; a nil or empty result
	// removes it, and when the chain is empty no later hook is called for that converted event. What is left after
	// the last hook is published in order, exactly as the hooks returned it: the executor adds nothing, so a hook
	// that returns the event it received publishes it with the extension key, and one that returns a new event
	// publishes it as built. The executor does not check the kind or the task of returned events; an a2a-go server
	// rejects an event of another task. Nothing of a chain is published before its last hook returns.
	//
	// adkEvent is the ADK event the A2A event came from: on the new stream without its long-running function calls
	// and responses, on the legacy stream as the runner yielded it. It is the same pointer for every call of the
	// chain and may be the runner's own event, so the hook must not modify it or any map it holds.
	//
	// Dropping or replacing an artifact update does not change the artifact bookkeeping of the new stream's default
	// conversion: a later update of the artifact still refers to it. The partial-artifact reset at the end of a run
	// is published only for an artifact of which at least one update was published, so a hook that drops every
	// update of a partial artifact also removes its reset.
	//
	// A non-nil error, or a nil element (a nil interface or a typed nil pointer) in the result, fails the
	// execution: the executor stops reading the runner and publishes a failed status update whose text is the
	// error's text, or "after event interceptor returned a nil event". The later hooks and the AfterAgent hooks do
	// not run, and nothing of the failing chain is published. A cancellation (the context is done, or the error
	// wraps [context.Canceled]) is yielded by [Executor.Execute] as an error, and no failed update is published.
	AfterEvent func(ctx InterceptorContext, event a2a.Event, adkEvent *session.Event) ([]a2a.Event, error)

	// AfterAgent runs once on the final status update of an execution that ended normally: completed, failed
	// because of an ADK error event, or input-required because of long-running function calls. On the legacy stream
	// the final artifact, when there is one, is published before the hooks run. It does not run
	// when the runner, a converter, the converter provider, the request converter, the session service or a hook
	// failed, on a cancellation, when the execution replies to a continuation that does not answer every pending
	// call, or when every long-running call converted to no A2A part.
	//
	// finalEvent is the update the executor built, holding the invocation metadata and, on the new stream,
	// [ADKExtensionURI], for the first hook, and the previous hook's result for a later one. The hook returns the update to publish in its
	// place, and the executor publishes it as returned, after [ExecutorConfig.AfterExecuteCallback] saw it. The
	// executor does not check the state or the task of the result: a result in a non-final state ends the stream
	// on that event, and an a2a-go server then keeps the execution open.
	//
	// A non-nil error, or a nil result with a nil error, replaces the final update with a failed status update
	// whose text is the error's text, or "after agent interceptor <index> returned a nil event", and the remaining
	// hooks do not run. A cancellation is yielded by [Executor.Execute] as an error, and no failed update is
	// published.
	AfterAgent func(ctx InterceptorContext, finalEvent *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error)
}

var (
	errNilRequestContext   = errors.New("returned a nil request context")
	errNilInterceptorEvent = errors.New("after event interceptor returned a nil event")
)

// runBeforeAgent passes reqCtx through the BeforeAgent hooks of list, first to last, and returns what the last one
// returned, or reqCtx when no entry has the hook. A hook error or a nil result stops the loop and is returned
// wrapped with the index of its entry.
func runBeforeAgent(ctx context.Context, list []ExecuteInterceptor, reqCtx *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
	for i, it := range list {
		if it.BeforeAgent == nil {
			continue
		}
		next, err := it.BeforeAgent(ctx, reqCtx)
		if err == nil && next == nil {
			err = errNilRequestContext
		}
		if err != nil {
			return nil, fmt.Errorf("before agent interceptor %d: %w", i, err)
		}
		reqCtx = next
	}
	return reqCtx, nil
}

// runAfterEvent runs the event chain of one converted event through the AfterEvent hooks of list and returns the
// events to publish in its place. A hook error or a nil element is returned as a [verbatimError] as soon as the
// hook returns it.
func runAfterEvent(ctx InterceptorContext, list []ExecuteInterceptor, event a2a.Event, adkEvent *session.Event) ([]a2a.Event, error) {
	chain := []a2a.Event{event}
	for _, it := range list {
		if it.AfterEvent == nil {
			continue
		}
		var next []a2a.Event
		for _, element := range chain {
			result, err := it.AfterEvent(ctx, element, adkEvent)
			if err != nil {
				return nil, verbatimError{err: err}
			}
			if hasNilEvent(result) {
				return nil, verbatimError{err: errNilInterceptorEvent}
			}
			next = append(next, result...)
		}
		chain = next
		if len(chain) == 0 {
			return nil, nil
		}
	}
	return chain, nil
}

// runAfterAgent passes final through the AfterAgent hooks of list, last to first, and returns what the last one
// called returned. A hook error is returned as it is; a nil result is an error naming the index of its entry.
func runAfterAgent(ctx InterceptorContext, list []ExecuteInterceptor, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
	for i, it := range slices.Backward(list) {
		hook := it.AfterAgent
		if hook == nil {
			continue
		}
		next, err := hook(ctx, final)
		if err != nil {
			return nil, err
		}
		if next == nil {
			return nil, fmt.Errorf("after agent interceptor %d returned a nil event", i)
		}
		final = next
	}
	return final, nil
}

// hasAfterEvent reports whether an entry of list has an AfterEvent hook.
func hasAfterEvent(list []ExecuteInterceptor) bool {
	return slices.ContainsFunc(list, func(it ExecuteInterceptor) bool { return it.AfterEvent != nil })
}

// hasAfterAgent reports whether an entry of list has an AfterAgent hook.
func hasAfterAgent(list []ExecuteInterceptor) bool {
	return slices.ContainsFunc(list, func(it ExecuteInterceptor) bool { return it.AfterAgent != nil })
}

// hasNilEvent reports whether events holds a nil interface or a typed nil pointer of one of the four types that
// implement [a2a.Event].
func hasNilEvent(events []a2a.Event) bool {
	for _, event := range events {
		switch v := event.(type) {
		case nil:
			return true
		case *a2a.Task:
			if v == nil {
				return true
			}
		case *a2a.Message:
			if v == nil {
				return true
			}
		case *a2a.TaskStatusUpdateEvent:
			if v == nil {
				return true
			}
		case *a2a.TaskArtifactUpdateEvent:
			if v == nil {
				return true
			}
		}
	}
	return false
}
