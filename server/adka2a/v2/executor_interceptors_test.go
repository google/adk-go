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
	"maps"
	"slices"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

// ixWorking is a working status update of hookTask whose message holds one text part.
func ixWorking(text string) *a2a.TaskStatusUpdateEvent {
	return a2a.NewStatusUpdateEvent(hookTask, a2a.TaskStateWorking, a2a.NewMessageForTask(a2a.MessageRoleAgent, hookTask, a2a.NewTextPart(text)))
}

// ixText is the text of part 0 of a status update's message or of an artifact update's artifact, and "" otherwise.
func ixText(event a2a.Event) string {
	switch v := event.(type) {
	case *a2a.TaskStatusUpdateEvent:
		if v.Status.Message != nil && len(v.Status.Message.Parts) > 0 {
			return v.Status.Message.Parts[0].Text()
		}
	case *a2a.TaskArtifactUpdateEvent:
		if v.Artifact != nil && len(v.Artifact.Parts) > 0 {
			return v.Artifact.Parts[0].Text()
		}
	}
	return ""
}

func ixIdentity(_ context.Context, reqCtx *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
	return reqCtx, nil
}

// ixPartialEvent is a partial model event holding one text part.
func ixPartialEvent(text string) *session.Event {
	return &session.Event{Author: "test", LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText(text))}
}

// The before-agent hooks run before the runner is resolved.
// Fails if: runBeforeAgent runs after RunnerProvider, so a provider failure leaves the hook uncalled; the new stream
// does not return the provider failure wrapped as "failed to create a runner".
func TestExecute_BeforeAgentRunsBeforeRunnerProvider(t *testing.T) {
	newExecutor := func(calls *int) *Executor {
		return NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
				return RunnerConfig{}, nil, errors.New("provider boom")
			},
			ExecuteInterceptors: []ExecuteInterceptor{{
				BeforeAgent: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
					*calls++
					return reqCtx, nil
				},
			}},
		})
	}

	t.Run("legacy stream", func(t *testing.T) {
		calls := 0

		res := collect(t.Context(), newExecutor(&calls), newHookRequest())

		if calls != 1 {
			t.Errorf("BeforeAgent calls = %d, want 1", calls)
		}
		if len(res.errs) != 0 {
			t.Errorf("Execute() errors = %v, want none", res.errs)
		}
		if diff := cmp.Diff([]string{"task:submitted", "status:failed"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"provider boom"}, statusTexts(lastStatus(t, res.events))); diff != "" {
			t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("new stream", func(t *testing.T) {
		calls := 0

		res := collect(requestADKExtension(t.Context()), newExecutor(&calls), newHookRequest())

		if calls != 1 {
			t.Errorf("BeforeAgent calls = %d, want 1", calls)
		}
		var errTexts []string
		for _, err := range res.errs {
			errTexts = append(errTexts, err.Error())
		}
		if diff := cmp.Diff([]string{"failed to create a runner: provider boom"}, errTexts); diff != "" {
			t.Errorf("Execute() errors mismatch (-want +got):\n%s", diff)
		}
		if len(res.events) != 0 {
			t.Errorf("Execute() events = %v, want none", describe(res.events))
		}
	})
}

// Each before-agent hook gets the previous hook's result, and every later step reads the last result.
// Fails if: hook 2 gets the caller's request instead of hook 1's result; a later step (runner provider,
// BeforeExecuteCallback, InterceptorContext, the Task, the request conversion) reads the caller's request.
func TestExecute_BeforeAgentReplacedRequestReachesEveryConsumer(t *testing.T) {
	run := newScriptedRun()
	provider := run.provider()
	var providerTaskID, callbackTaskID, contextTaskID a2a.TaskID
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext, p *plugin.Plugin) (RunnerConfig, Runner, error) {
			providerTaskID = reqCtx.TaskID
			return provider(ctx, reqCtx, p)
		},
		BeforeExecuteCallback: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) (context.Context, error) {
			callbackTaskID = reqCtx.TaskID
			return ctx, nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{
			{BeforeAgent: func(_ context.Context, reqCtx *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
				c := *reqCtx
				c.TaskID = "replaced"
				c.ContextID = "ctx-r"
				return &c, nil
			}},
			{BeforeAgent: func(_ context.Context, reqCtx *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
				c := *reqCtx
				c.TaskID += "-2"
				return &c, nil
			}},
			{AfterAgent: func(ctx InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				contextTaskID = ctx.RequestContext().TaskID
				return final, nil
			}},
		},
	})

	res := collect(t.Context(), executor, newHookRequest())

	got := []a2a.TaskID{providerTaskID, callbackTaskID, contextTaskID}
	if diff := cmp.Diff([]a2a.TaskID{"replaced-2", "replaced-2", "replaced-2"}, got); diff != "" {
		t.Errorf("task IDs seen by provider, BeforeExecuteCallback, InterceptorContext mismatch (-want +got):\n%s", diff)
	}
	if len(res.events) == 0 {
		t.Fatalf("Execute() yielded no events, errors = %v", res.errs)
	}
	task, ok := res.events[0].(*a2a.Task)
	if !ok {
		t.Fatalf("event 0 = %T, want *a2a.Task", res.events[0])
	}
	if task.ID != "replaced-2" || task.ContextID != "ctx-r" {
		t.Errorf("Task = (%s, %s), want (replaced-2, ctx-r)", task.ID, task.ContextID)
	}
	if task.Metadata != nil {
		t.Errorf("Task metadata = %v, want nil", task.Metadata)
	}
	working, ok := res.events[1].(*a2a.TaskStatusUpdateEvent)
	if !ok {
		t.Fatalf("event 1 = %T, want *a2a.TaskStatusUpdateEvent", res.events[1])
	}
	if working.Metadata["adk_session_id"] != "ctx-r" || working.Metadata["adk_user_id"] != "A2A_USER_ctx-r" {
		t.Errorf("working update metadata = %v, want adk_session_id ctx-r and adk_user_id A2A_USER_ctx-r", working.Metadata)
	}
}

// A before-agent failure ends Execute with one error and publishes nothing.
// Fails if: the second requireRequest is dropped; the index is missing or one-based; a later hook runs after an
// error; a nil result reaches requireRequest; the hook's error loses its chain; the failure is published.
func TestExecute_BeforeAgentFailureEndsExecuteWithoutEvents(t *testing.T) {
	hookErr := errors.New("hook boom")
	replace := func(edit func(c *a2asrv.ExecutorContext)) func(context.Context, *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
		return func(_ context.Context, reqCtx *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
			c := *reqCtx
			edit(&c)
			return &c, nil
		}
	}
	testCases := []struct {
		name           string
		hook0, hook1   func(context.Context, *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error)
		wantErrText    string
		wantErrIs      error
		wantHook2Calls int
	}{
		{
			name:  "hook 1 returns an error",
			hook0: ixIdentity,
			hook1: func(context.Context, *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
				return nil, hookErr
			},
			wantErrText: "before agent interceptor 1: hook boom",
			wantErrIs:   hookErr,
		},
		{
			name: "hook 0 returns nil",
			hook0: func(context.Context, *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
				return nil, nil
			},
			hook1:       ixIdentity,
			wantErrText: "before agent interceptor 0: returned a nil request context",
		},
		{
			name:           "message removed",
			hook0:          replace(func(c *a2asrv.ExecutorContext) { c.Message = nil }),
			hook1:          ixIdentity,
			wantErrText:    "message not provided",
			wantHook2Calls: 1,
		},
		{
			name:           "task ID removed",
			hook0:          replace(func(c *a2asrv.ExecutorContext) { c.TaskID = "" }),
			hook1:          ixIdentity,
			wantErrText:    "task ID not provided",
			wantHook2Calls: 1,
		},
		{
			name:           "context ID removed",
			hook0:          replace(func(c *a2asrv.ExecutorContext) { c.ContextID = "" }),
			hook1:          ixIdentity,
			wantErrText:    "context ID not provided",
			wantHook2Calls: 1,
		},
		{
			name: "hook 0 reports cancellation",
			hook0: func(context.Context, *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
				return nil, fmt.Errorf("stop: %w", context.Canceled)
			},
			hook1:       ixIdentity,
			wantErrText: "before agent interceptor 0: stop: context canceled",
			wantErrIs:   context.Canceled,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			providerCalls, hook2Calls := 0, 0
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
					providerCalls++
					return RunnerConfig{}, nil, errors.New("provider called")
				},
				ExecuteInterceptors: []ExecuteInterceptor{
					{BeforeAgent: tc.hook0},
					{BeforeAgent: tc.hook1},
					{BeforeAgent: func(_ context.Context, reqCtx *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
						hook2Calls++
						return reqCtx, nil
					}},
				},
			})

			res := collect(t.Context(), executor, newHookRequest())

			if len(res.errs) != 1 {
				t.Fatalf("Execute() errors = %v, want one", res.errs)
			}
			if got := res.errs[0].Error(); got != tc.wantErrText {
				t.Errorf("Execute() error = %q, want %q", got, tc.wantErrText)
			}
			if tc.wantErrIs != nil && !errors.Is(res.errs[0], tc.wantErrIs) {
				t.Errorf("errors.Is(%v, %v) = false, want true", res.errs[0], tc.wantErrIs)
			}
			if len(res.events) != 0 {
				t.Errorf("Execute() events = %v, want none", describe(res.events))
			}
			if providerCalls != 0 {
				t.Errorf("RunnerProvider calls = %d, want 0", providerCalls)
			}
			if hook2Calls != tc.wantHook2Calls {
				t.Errorf("hook 2 calls = %d, want %d", hook2Calls, tc.wantHook2Calls)
			}
		})
	}
}

// The first after-event hook sees the invocation metadata and the extension key, and chain output is published as
// returned.
// Fails if: the chain runs before the invocation metadata merge (the hook sees "spoofed" and no ids); chain output
// goes through the sink that adds the extension key (row 2's replacement gains it).
func TestExecute_AfterEventFirstHookSeesInvocationMetadata(t *testing.T) {
	wantSeen := map[string]any{
		"own":            "x",
		"adk_app_name":   hookAppName,
		"adk_user_id":    hookUserID,
		"adk_session_id": hookContextID,
		ADKExtensionURI:  wantExtensionValue(),
	}
	replacement := a2a.NewStatusUpdateEvent(hookTask, a2a.TaskStateWorking, nil)
	testCases := []struct {
		name      string
		replace   bool
		wantEvent func(t *testing.T, event a2a.Event)
	}{
		{
			name: "returned unchanged",
			wantEvent: func(t *testing.T, event a2a.Event) {
				if diff := cmp.Diff(wantSeen, event.Meta()); diff != "" {
					t.Errorf("event 2 metadata mismatch (-want +got):\n%s", diff)
				}
			},
		},
		{
			name:    "replaced by a later hook",
			replace: true,
			wantEvent: func(t *testing.T, event a2a.Event) {
				if event != a2a.Event(replacement) {
					t.Fatalf("event 2 = %v, want the replacement", event)
				}
				if replacement.Metadata != nil {
					t.Errorf("replacement metadata = %v, want nil", replacement.Metadata)
				}
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			replacement.Metadata = nil
			var seen map[string]any
			interceptors := []ExecuteInterceptor{{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				seen = maps.Clone(event.Meta())
				return []a2a.Event{event}, nil
			}}}
			if tc.replace {
				interceptors = append(interceptors, ExecuteInterceptor{AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
					return []a2a.Event{replacement}, nil
				}})
			}
			run := newScriptedRun(textEvent("one"))
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				ADKEventConverterProvider: converterProvider(func(*session.Event) ([]a2a.Event, error) {
					event := a2a.NewStatusUpdateEvent(hookTask, a2a.TaskStateWorking, nil)
					event.Metadata = map[string]any{"own": "x", "adk_app_name": "spoofed"}
					return []a2a.Event{event}, nil
				}),
				ExecuteInterceptors: interceptors,
			})

			res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

			if diff := cmp.Diff(wantSeen, seen); diff != "" {
				t.Errorf("metadata seen by the first hook mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working", "status:completed"}, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			tc.wantEvent(t, res.events[2])
		})
	}
}

// One fanned-out element can be dropped while the other goes on, and an entry without an after-event hook is skipped.
// Fails if: one nil result stops the whole chain; the zero entry's nil AfterEvent is called.
func TestExecute_AfterEventDropsOneFannedEventAndKeepsTheOther(t *testing.T) {
	var counterSeen []string
	run := newScriptedRun(textEvent("one"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		ExecuteInterceptors: []ExecuteInterceptor{
			{AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
				return []a2a.Event{ixWorking("a"), ixWorking("b")}, nil
			}},
			{},
			{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				if ixText(event) == "a" {
					return nil, nil
				}
				return []a2a.Event{event}, nil
			}},
			{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				counterSeen = append(counterSeen, ixText(event))
				return []a2a.Event{event}, nil
			}},
		},
	})

	res := collect(t.Context(), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working", "artifact", "status:completed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if got := ixText(res.events[2]); got != "b" {
		t.Errorf("event 2 text = %q, want %q", got, "b")
	}
	if diff := cmp.Diff([]string{"b"}, counterSeen); diff != "" {
		t.Errorf("last hook saw texts mismatch (-want +got):\n%s", diff)
	}
}

// The chain starts again for each converted event of one ADK event.
// Fails if: an empty chain ends the publication of the ADK event instead of going to its next converted event.
func TestExecute_AfterEventChainRestartsForEachConvertedEvent(t *testing.T) {
	var hook2Seen []string
	run := newScriptedRun(textEvent("one"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		ADKEventConverterProvider: converterProvider(func(*session.Event) ([]a2a.Event, error) {
			return []a2a.Event{ixWorking("a"), ixWorking("b")}, nil
		}),
		ExecuteInterceptors: []ExecuteInterceptor{
			{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				if ixText(event) == "a" {
					return nil, nil
				}
				return []a2a.Event{event}, nil
			}},
			{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				hook2Seen = append(hook2Seen, ixText(event))
				return []a2a.Event{event}, nil
			}},
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working", "status:completed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if got := ixText(res.events[2]); got != "b" {
		t.Errorf("event 2 text = %q, want %q", got, "b")
	}
	if diff := cmp.Diff([]string{"b"}, hook2Seen); diff != "" {
		t.Errorf("hook 2 saw texts mismatch (-want +got):\n%s", diff)
	}
}

// An after-event hook error fails the task with the bare error text and the metadata of the ADK event being
// converted, and stops the runner.
// Fails if: the text gets the "processor failed: " prefix; the failed update lacks the invocation or event
// metadata; after-agent hooks run; the runner keeps going.
func TestExecute_AfterEventFailureFailsTask(t *testing.T) {
	run := newScriptedRun(textEvent("one"), textEvent("two"), textEvent("three"))
	afterEventCalls, afterAgentCalls := 0, 0
	var afterErr error
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		AfterExecuteCallback: func(_ ExecutorContext, _ *a2a.TaskStatusUpdateEvent, err error) error {
			afterErr = err
			return nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{{
			AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				afterEventCalls++
				if afterEventCalls == 2 {
					return nil, errors.New("hook boom")
				}
				return []a2a.Event{event}, nil
			},
			AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				afterAgentCalls++
				return final, nil
			},
		}},
	})

	res := collect(t.Context(), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working", "status:failed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	failed := lastStatus(t, res.events)
	if diff := cmp.Diff([]string{"hook boom"}, statusTexts(failed)); diff != "" {
		t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
	}
	if _, ok := failed.Status.Message.Parts[0].Meta()[metadataIsErrMessageKey]; ok {
		t.Errorf("failed part has %s, want none", metadataIsErrMessageKey)
	}
	if failed.Metadata != nil {
		t.Errorf("failed metadata = %v, want nil", failed.Metadata)
	}
	if afterErr == nil || afterErr.Error() != "hook boom" {
		t.Errorf("AfterExecuteCallback error = %v, want hook boom", afterErr)
	}
	if afterAgentCalls != 0 {
		t.Errorf("AfterAgent calls = %d, want 0", afterAgentCalls)
	}
	if n := run.yieldedCount(); n != 2 {
		t.Errorf("runner yielded %d events, want 2", n)
	}
}

// A nil element in an after-event result fails the task as soon as the hook returns it.
// Fails if: the nil check is removed; it finds only a nil interface; it misses a typed nil of one of the four
// event types; it runs after the whole chain, so the next hook gets the nil element; the valid elements of the
// failing chain are published.
func TestExecute_AfterEventNilEventFailsTask(t *testing.T) {
	testCases := []struct {
		name   string
		result []a2a.Event
	}{
		{name: "nil interface", result: []a2a.Event{nil}},
		{name: "typed nil task", result: []a2a.Event{(*a2a.Task)(nil)}},
		{name: "typed nil message", result: []a2a.Event{(*a2a.Message)(nil)}},
		{name: "typed nil status update", result: []a2a.Event{(*a2a.TaskStatusUpdateEvent)(nil)}},
		{name: "typed nil artifact update", result: []a2a.Event{(*a2a.TaskArtifactUpdateEvent)(nil)}},
		{name: "valid then nil", result: []a2a.Event{ixWorking("valid"), nil}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			secondCalls := 0
			run := newScriptedRun(textEvent("one"))
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				ExecuteInterceptors: []ExecuteInterceptor{
					{AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
						return tc.result, nil
					}},
					{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
						secondCalls++
						return []a2a.Event{event}, nil
					}},
				},
			})

			res := collect(t.Context(), executor, newHookRequest())

			if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:failed"}, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff([]string{"after event interceptor returned a nil event"}, statusTexts(lastStatus(t, res.events))); diff != "" {
				t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
			}
			if secondCalls != 0 {
				t.Errorf("second hook calls = %d, want 0", secondCalls)
			}
		})
	}
}

// A cancellation reported by an after-event hook is returned from Execute and not published.
// Fails if: the hook error is wrapped so that errors.Is does not find context.Canceled; it is published as a
// failed update.
func TestExecute_AfterEventCancellationIsReturned(t *testing.T) {
	testCases := []struct {
		name string
		hook func(cancel context.CancelFunc) func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error)
	}{
		{
			name: "context canceled",
			hook: func(cancel context.CancelFunc) func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
				return func(ctx InterceptorContext, _ a2a.Event, _ *session.Event) ([]a2a.Event, error) {
					cancel()
					return nil, ctx.Err()
				}
			},
		},
		{
			name: "error wraps context.Canceled",
			hook: func(context.CancelFunc) func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
				return func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
					return nil, fmt.Errorf("x: %w", context.Canceled)
				}
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			afterExecuteCalls := 0
			run := newScriptedRun(textEvent("one"))
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				AfterExecuteCallback: func(ExecutorContext, *a2a.TaskStatusUpdateEvent, error) error {
					afterExecuteCalls++
					return nil
				},
				ExecuteInterceptors: []ExecuteInterceptor{{AfterEvent: tc.hook(cancel)}},
			})

			res := collect(ctx, executor, newHookRequest())

			if len(res.errs) != 1 || !errors.Is(res.errs[0], context.Canceled) {
				t.Errorf("Execute() errors = %v, want one wrapping context.Canceled", res.errs)
			}
			if diff := cmp.Diff([]string{"task:submitted", "status:working"}, describe(res.events)); diff != "" {
				t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if afterExecuteCalls != 0 {
				t.Errorf("AfterExecuteCallback calls = %d, want 0", afterExecuteCalls)
			}
		})
	}
}

// After-event output is not validated: a hook may return a Message, which is published, or an artifact update
// without an artifact.
// Fails if: the converter's result check is applied to hook output, failing the run; the executor reads the artifact
// of a returned artifact update that has none (nil dereference).
func TestExecute_AfterEventOutputIsNotValidated(t *testing.T) {
	testCases := []struct {
		name       string
		result     a2a.Event
		wantEvents []string
	}{
		{
			name:       "message",
			result:     a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("m")),
			wantEvents: []string{"task:submitted", "status:working", "*a2a.Message", "status:completed"},
		},
		{
			name:       "artifact update without an artifact",
			result:     &a2a.TaskArtifactUpdateEvent{TaskID: hookTaskID, ContextID: hookContextID},
			wantEvents: []string{"task:submitted", "status:working", "artifact", "status:completed"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(textEvent("one"))
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				ExecuteInterceptors: []ExecuteInterceptor{{AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
					return []a2a.Event{tc.result}, nil
				}}},
			})

			res := collect(t.Context(), executor, newHookRequest())

			if diff := cmp.Diff(tc.wantEvents, describe(res.events)); diff != "" {
				t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// AfterEventCallback runs on the converted artifact update before the chain, and never on hook output.
// Fails if: the chain runs before the callback (the hook sees "one"); the callback runs on hook output.
func TestExecute_AfterEventCallbackRunsBeforeTheChain(t *testing.T) {
	callbackCalls := 0
	var hookSeen string
	run := newScriptedRun(textEvent("one"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		AfterEventCallback: func(_ ExecutorContext, _ *session.Event, processed *a2a.TaskArtifactUpdateEvent) error {
			callbackCalls++
			processed.Artifact.Parts = a2a.ContentParts{a2a.NewTextPart("edited")}
			return nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
			hookSeen = ixText(event)
			return []a2a.Event{ixWorking("r")}, nil
		}}},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if hookSeen != "edited" {
		t.Errorf("hook saw text %q, want %q", hookSeen, "edited")
	}
	if callbackCalls != 1 {
		t.Errorf("AfterEventCallback calls = %d, want 1", callbackCalls)
	}
	if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working", "status:completed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"r"}, statusTexts(res.events[2].(*a2a.TaskStatusUpdateEvent))); diff != "" {
		t.Errorf("event 2 texts mismatch (-want +got):\n%s", diff)
	}
}

// The after-event hook gets a copy of the ADK event without its long-running parts, while AfterEventCallback keeps
// getting the runner's event.
// Fails if: the hook gets the runner's event; AfterEventCallback starts getting the filtered copy.
func TestExecute_AfterEventHookSeesFilteredADKEvent(t *testing.T) {
	runnerEvent := &session.Event{
		Author:             "test",
		LongRunningToolIDs: []string{"c1"},
		LLMResponse: modelResponseFromParts(
			genai.NewPartFromText("hello"),
			&genai.Part{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "ask"}},
		),
	}
	run := newScriptedRun(runnerEvent)
	var hookParts []*genai.Part
	callbackParts := -1
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		AfterEventCallback: func(_ ExecutorContext, event *session.Event, _ *a2a.TaskArtifactUpdateEvent) error {
			callbackParts = len(event.Content.Parts)
			return nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{{AfterEvent: func(_ InterceptorContext, event a2a.Event, adkEvent *session.Event) ([]a2a.Event, error) {
			hookParts = adkEvent.Content.Parts
			return []a2a.Event{event}, nil
		}}},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if len(hookParts) != 1 || hookParts[0].Text != "hello" {
		t.Errorf("hook saw parts %+v, want one text part %q", hookParts, "hello")
	}
	if callbackParts != 2 {
		t.Errorf("AfterEventCallback saw %d parts, want 2", callbackParts)
	}
	if n := len(runnerEvent.Content.Parts); n != 2 {
		t.Errorf("runner's event has %d parts after the run, want 2", n)
	}
	if got := lastStatus(t, res.events).Status.State; got != a2a.TaskStateInputRequired {
		t.Errorf("final state = %s, want input-required", got)
	}
}

// A consumer that stops reading in the middle of a chain's output ends the run quietly; the chain was computed in
// full before its first element was published.
// Fails if: the chain's publish loop ignores yield's false (the range-over-func panic); the next ADK event is
// processed.
func TestExecute_ConsumerStopInsideAChainEndsQuietly(t *testing.T) {
	counterCalls := 0
	run := newScriptedRun(textEvent("one"), textEvent("two"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		ExecuteInterceptors: []ExecuteInterceptor{
			{AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
				return []a2a.Event{ixWorking("a"), ixWorking("b")}, nil
			}},
			{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				counterCalls++
				return []a2a.Event{event}, nil
			}},
		},
	})

	var got []a2a.Event
	executor.Execute(t.Context(), newHookRequest())(func(event a2a.Event, err error) bool {
		if err != nil {
			t.Errorf("Execute() error = %v, want none", err)
		}
		got = append(got, event)
		return ixText(event) != "a"
	})

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working"}, describe(got)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if text := ixText(got[2]); text != "a" {
		t.Errorf("last event text = %q, want %q", text, "a")
	}
	if counterCalls != 2 {
		t.Errorf("second hook calls = %d, want 2", counterCalls)
	}
	if n := run.yieldedCount(); n != 1 {
		t.Errorf("runner yielded %d events, want 1", n)
	}
}

// Interceptors without after-event or after-agent hooks keep the extension key on a converted status update,
// and on the final update after AfterExecuteCallback.
// Fails if: the key is not set on a converted status update before the chain; a list without after-agent hooks
// publishes the final update through the sink that adds nothing, so the key the callback removed stays off.
func TestExecute_InterceptorsWithoutAfterEventKeepTheExtensionKey(t *testing.T) {
	run := newScriptedRun(textEvent("one"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		ADKEventConverterProvider: converterProvider(func(*session.Event) ([]a2a.Event, error) {
			return []a2a.Event{a2a.NewStatusUpdateEvent(hookTask, a2a.TaskStateWorking, nil)}, nil
		}),
		AfterExecuteCallback: func(_ ExecutorContext, final *a2a.TaskStatusUpdateEvent, _ error) error {
			final.Metadata = map[string]any{"cb": true}
			return nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{{BeforeAgent: ixIdentity}, {}},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working", "status:completed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(wantInvocationMeta(), res.events[2].Meta()); diff != "" {
		t.Errorf("converted status metadata mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]any{"cb": true, ADKExtensionURI: wantExtensionValue()}, res.events[3].Meta()); diff != "" {
		t.Errorf("final metadata mismatch (-want +got):\n%s", diff)
	}
}

// The after-agent hook gets the final update of every normal end, with the invocation metadata and the extension
// key.
// Fails if: the phase skips the end of a run with an ADK error event; the key is set after the hooks or not at all.
func TestExecute_AfterAgentReceivesTheFinalUpdate(t *testing.T) {
	baseMeta := map[string]any{
		"adk_app_name":   hookAppName,
		"adk_user_id":    hookUserID,
		"adk_session_id": hookContextID,
		ADKExtensionURI:  wantExtensionValue(),
	}
	errorMeta := maps.Clone(baseMeta)
	errorMeta["adk_author"] = "test"
	testCases := []struct {
		name      string
		events    []*session.Event
		wantState a2a.TaskState
		wantTexts []string
		wantMeta  map[string]any
	}{
		{name: "completed", wantState: a2a.TaskStateCompleted, wantMeta: baseMeta},
		{
			name:      "error event",
			events:    []*session.Event{{Author: "test", LLMResponse: model.LLMResponse{ErrorMessage: "boom"}}},
			wantState: a2a.TaskStateFailed,
			wantTexts: []string{"boom"},
			wantMeta:  errorMeta,
		},
		{
			name:      "long-running call",
			events:    []*session.Event{longRunningCall("c1", "do_thing")},
			wantState: a2a.TaskStateInputRequired,
			wantTexts: []string{""},
			wantMeta:  baseMeta,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			var gotState a2a.TaskState
			var gotTexts []string
			var gotMeta map[string]any
			run := newScriptedRun(tc.events...)
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				ExecuteInterceptors: []ExecuteInterceptor{{AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
					calls++
					gotState, gotTexts, gotMeta = final.Status.State, statusTexts(final), maps.Clone(final.Metadata)
					return final, nil
				}}},
			})

			collect(requestADKExtension(t.Context()), executor, newHookRequest())

			if calls != 1 {
				t.Fatalf("AfterAgent calls = %d, want 1", calls)
			}
			if gotState != tc.wantState {
				t.Errorf("hook saw state %s, want %s", gotState, tc.wantState)
			}
			if diff := cmp.Diff(tc.wantTexts, gotTexts); diff != "" {
				t.Errorf("hook saw texts mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantMeta, gotMeta); diff != "" {
				t.Errorf("hook saw metadata mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// The update an after-agent hook returns is what AfterExecuteCallback sees and what is published, as returned.
// Fails if: after-agent output goes through the sink that adds the extension key (row 1 gains it);
// AfterExecuteCallback runs before the hooks (row 1: it sees completed); the key is not set before the hooks (row 2
// loses it).
func TestExecute_AfterAgentOutputPublishedAsReturned(t *testing.T) {
	replacement := a2a.NewStatusUpdateEvent(hookTask, a2a.TaskStateWorking, nil)
	testCases := []struct {
		name          string
		hook          func(InterceptorContext, *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error)
		wantLast      func(t *testing.T, last *a2a.TaskStatusUpdateEvent)
		wantSeenState a2a.TaskState
	}{
		{
			name: "replacement without the key",
			hook: func(InterceptorContext, *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				replacement.Metadata = map[string]any{"r": 1}
				return replacement, nil
			},
			wantLast: func(t *testing.T, last *a2a.TaskStatusUpdateEvent) {
				if last != replacement {
					t.Errorf("last event = %v, want the replacement", last)
				}
				if diff := cmp.Diff(map[string]any{"r": 1}, last.Metadata); diff != "" {
					t.Errorf("last event metadata mismatch (-want +got):\n%s", diff)
				}
			},
			wantSeenState: a2a.TaskStateWorking,
		},
		{
			name: "received update passed on",
			hook: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				return final, nil
			},
			wantLast: func(t *testing.T, last *a2a.TaskStatusUpdateEvent) {
				if diff := cmp.Diff(wantLegacyMeta(), last.Metadata); diff != "" {
					t.Errorf("last event metadata mismatch (-want +got):\n%s", diff)
				}
			},
			wantSeenState: a2a.TaskStateCompleted,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var seenState a2a.TaskState
			run := newScriptedRun()
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				AfterExecuteCallback: func(_ ExecutorContext, final *a2a.TaskStatusUpdateEvent, _ error) error {
					seenState = final.Status.State
					return nil
				},
				ExecuteInterceptors: []ExecuteInterceptor{{AfterAgent: tc.hook}},
			})

			res := collect(t.Context(), executor, newHookRequest())

			tc.wantLast(t, lastStatus(t, res.events))
			if seenState != tc.wantSeenState {
				t.Errorf("AfterExecuteCallback saw state %s, want %s", seenState, tc.wantSeenState)
			}
		})
	}
}

// The after-agent hooks run only on a normal end.
// Fails if: runAfterAgent runs on the failure paths of writeFinalTaskStatus, or before the finalError check.
func TestExecute_AfterAgentNotCalledOnAbnormalEnd(t *testing.T) {
	dropCalls := func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
		if part.FunctionCall != nil {
			return nil, nil
		}
		return []*a2a.Part{a2a.NewTextPart(part.Text)}, nil
	}
	testCases := []struct {
		name      string
		setup     func(t *testing.T, run *scriptedRun, cfg *ExecutorConfig, req *a2asrv.ExecutorContext)
		wantState a2a.TaskState
		wantTexts []string
	}{
		{
			name: "runner failure",
			setup: func(_ *testing.T, run *scriptedRun, _ *ExecutorConfig, _ *a2asrv.ExecutorContext) {
				run.failWith = errors.New("boom")
			},
			wantState: a2a.TaskStateFailed,
			wantTexts: []string{"agent run failed: boom"},
		},
		{
			name: "request converter failure",
			setup: func(_ *testing.T, _ *scriptedRun, cfg *ExecutorConfig, _ *a2asrv.ExecutorContext) {
				cfg.RequestConverter = func(context.Context, *a2asrv.ExecutorContext, A2APartConverter) (RunRequest, error) {
					return RunRequest{}, errors.New("conv boom")
				}
			},
			wantState: a2a.TaskStateFailed,
			wantTexts: []string{"conv boom"},
		},
		{
			name: "converter provider failure",
			setup: func(_ *testing.T, _ *scriptedRun, cfg *ExecutorConfig, _ *a2asrv.ExecutorContext) {
				cfg.ADKEventConverterProvider = func(context.Context, a2a.TaskInfo, GenAIPartConverter) (ADKEventConverter, error) {
					return nil, errors.New("prov boom")
				}
			},
			wantState: a2a.TaskStateFailed,
			wantTexts: []string{"prov boom"},
		},
		{
			name: "long-running parts converted to nothing",
			setup: func(_ *testing.T, run *scriptedRun, cfg *ExecutorConfig, _ *a2asrv.ExecutorContext) {
				run.events = []*session.Event{textEvent("before"), longRunningCall("c1", "do_thing")}
				cfg.GenAIPartConverter = dropCalls
			},
			wantState: a2a.TaskStateFailed,
			wantTexts: []string{"Long-running function calls produced no A2A response parts"},
		},
		{
			name: "unanswered continuation",
			setup: func(t *testing.T, _ *scriptedRun, _ *ExecutorConfig, req *a2asrv.ExecutorContext) {
				req.StoredTask = pendingCallTask(t, a2a.TaskStateInputRequired)
			},
			wantState: a2a.TaskStateInputRequired,
			wantTexts: []string{"", `no input provided for function call ID "c1"`},
		},
		{
			name: "session creation failure",
			setup: func(_ *testing.T, run *scriptedRun, _ *ExecutorConfig, _ *a2asrv.ExecutorContext) {
				run.sessions = &testSessionService{Service: session.InMemoryService(), createErr: true}
			},
			wantState: a2a.TaskStateFailed,
			wantTexts: []string{"failed to create a session: session creation failed"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			run := newScriptedRun()
			req := newHookRequest()
			cfg := ExecutorConfig{
				ExposeErrorDetails: true,
				ExecuteInterceptors: []ExecuteInterceptor{{AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
					calls++
					return final, nil
				}}},
			}
			tc.setup(t, run, &cfg, req)
			cfg.RunnerProvider = run.provider()
			executor := NewExecutor(cfg)

			res := collect(requestADKExtension(t.Context()), executor, req)

			if calls != 0 {
				t.Errorf("AfterAgent calls = %d, want 0", calls)
			}
			last := lastStatus(t, res.events)
			if last.Status.State != tc.wantState {
				t.Errorf("last state = %s, want %s", last.Status.State, tc.wantState)
			}
			if diff := cmp.Diff(tc.wantTexts, statusTexts(last)); diff != "" {
				t.Errorf("last texts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// An after-agent failure replaces the final update with a failed update carrying the run's invocation metadata,
// and the outer hooks do not run.
// Fails if: the text gets a prefix; the failed update lacks the invocation metadata; the remaining hooks run after a
// failure; a nil result is published; a cancellation is published; the hooks run first to last.
func TestExecute_AfterAgentFailureFailsTask(t *testing.T) {
	newExecutor := func(inner func() (*a2a.TaskStatusUpdateEvent, error), outerCalls, afterExecuteCalls *int, afterErr *error) *Executor {
		return NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider:     newScriptedRun().provider(),
			AfterExecuteCallback: func(_ ExecutorContext, _ *a2a.TaskStatusUpdateEvent, err error) error {
				*afterExecuteCalls++
				*afterErr = err
				return nil
			},
			ExecuteInterceptors: []ExecuteInterceptor{
				{AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
					*outerCalls++
					return final, nil
				}},
				{AfterAgent: func(InterceptorContext, *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
					return inner()
				}},
			},
		})
	}

	t.Run("inner hook returns an error", func(t *testing.T) {
		hookErr := errors.New("hook boom")
		var outerCalls, afterExecuteCalls int
		var afterErr error
		executor := newExecutor(func() (*a2a.TaskStatusUpdateEvent, error) { return nil, hookErr }, &outerCalls, &afterExecuteCalls, &afterErr)

		res := collect(t.Context(), executor, newHookRequest())

		last := lastStatus(t, res.events)
		if last.Status.State != a2a.TaskStateFailed {
			t.Errorf("last state = %s, want failed", last.Status.State)
		}
		if diff := cmp.Diff([]string{"hook boom"}, statusTexts(last)); diff != "" {
			t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
		}
		if last.Metadata != nil {
			t.Errorf("failed metadata = %v, want nil", last.Metadata)
		}
		if outerCalls != 0 {
			t.Errorf("outer hook calls = %d, want 0", outerCalls)
		}
		if !errors.Is(afterErr, hookErr) {
			t.Errorf("AfterExecuteCallback error = %v, want %v", afterErr, hookErr)
		}
	})

	t.Run("inner hook returns an error on the new stream", func(t *testing.T) {
		hookErr := errors.New("hook boom")
		var outerCalls, afterExecuteCalls int
		var afterErr error
		executor := newExecutor(func() (*a2a.TaskStatusUpdateEvent, error) { return nil, hookErr }, &outerCalls, &afterExecuteCalls, &afterErr)

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

		last := lastStatus(t, res.events)
		if last.Status.State != a2a.TaskStateFailed {
			t.Errorf("last state = %s, want failed", last.Status.State)
		}
		if diff := cmp.Diff([]string{"hook boom"}, statusTexts(last)); diff != "" {
			t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(wantInvocationMeta(), last.Metadata); diff != "" {
			t.Errorf("failed metadata mismatch (-want +got):\n%s", diff)
		}
		if outerCalls != 0 {
			t.Errorf("outer hook calls = %d, want 0", outerCalls)
		}
		if !errors.Is(afterErr, hookErr) {
			t.Errorf("AfterExecuteCallback error = %v, want %v", afterErr, hookErr)
		}
	})

	t.Run("inner hook returns nil", func(t *testing.T) {
		var outerCalls, afterExecuteCalls int
		var afterErr error
		executor := newExecutor(func() (*a2a.TaskStatusUpdateEvent, error) { return nil, nil }, &outerCalls, &afterExecuteCalls, &afterErr)

		res := collect(t.Context(), executor, newHookRequest())

		last := lastStatus(t, res.events)
		if last.Status.State != a2a.TaskStateFailed {
			t.Errorf("last state = %s, want failed", last.Status.State)
		}
		if diff := cmp.Diff([]string{"after agent interceptor 1 returned a nil event"}, statusTexts(last)); diff != "" {
			t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
		}
		if outerCalls != 0 {
			t.Errorf("outer hook calls = %d, want 0", outerCalls)
		}
	})

	t.Run("inner hook reports cancellation", func(t *testing.T) {
		var outerCalls, afterExecuteCalls int
		var afterErr error
		executor := newExecutor(func() (*a2a.TaskStatusUpdateEvent, error) {
			return nil, fmt.Errorf("x: %w", context.Canceled)
		}, &outerCalls, &afterExecuteCalls, &afterErr)

		res := collect(t.Context(), executor, newHookRequest())

		if len(res.errs) != 1 || !errors.Is(res.errs[0], context.Canceled) {
			t.Errorf("Execute() errors = %v, want one wrapping context.Canceled", res.errs)
		}
		if diff := cmp.Diff([]string{"task:submitted", "status:working"}, describe(res.events)); diff != "" {
			t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if afterExecuteCalls != 0 {
			t.Errorf("AfterExecuteCallback calls = %d, want 0", afterExecuteCalls)
		}
	})
}

// ixGeneratingSessions gives the session ID "generated-1" to a session created without one.
type ixGeneratingSessions struct {
	session.Service
}

func (s ixGeneratingSessions) Create(ctx context.Context, req *session.CreateRequest) (*session.CreateResponse, error) {
	if req.SessionID == "" {
		c := *req
		c.SessionID = "generated-1"
		req = &c
	}
	return s.Service.Create(ctx, req)
}

// Both later phases get the same InterceptorContext, which holds the provider's app name, the converter's user ID
// and the resolved session ID.
// Fails if: AppName returns the agent name; SessionID returns the converter's empty ID; each phase builds its own
// context.
func TestExecute_InterceptorContextIsOnePerExecution(t *testing.T) {
	run := newScriptedRun(textEvent("one"))
	cfg := RunnerConfig{
		AppName:        "app-1",
		Agent:          utils.Must(agent.New(agent.Config{Name: "agent-1"})),
		SessionService: ixGeneratingSessions{Service: session.InMemoryService()},
	}
	var eventCtx, agentCtx InterceptorContext
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
			return cfg, &testRunner{runFunc: run.run}, nil
		},
		RequestConverter: func(context.Context, *a2asrv.ExecutorContext, A2APartConverter) (RunRequest, error) {
			return RunRequest{UserID: "u-1", Content: genai.NewContentFromText("hi", genai.RoleUser)}, nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{{
			AfterEvent: func(ctx InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				eventCtx = ctx
				return []a2a.Event{event}, nil
			},
			AfterAgent: func(ctx InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				agentCtx = ctx
				return final, nil
			},
		}},
	})

	collect(t.Context(), executor, newHookRequest())

	for name, ctx := range map[string]InterceptorContext{"AfterEvent": eventCtx, "AfterAgent": agentCtx} {
		if ctx == nil {
			t.Errorf("%s context = nil, want the execution's", name)
			continue
		}
		got := []string{ctx.AppName(), ctx.UserID(), ctx.SessionID(), string(ctx.RequestContext().TaskID)}
		if diff := cmp.Diff([]string{"app-1", "u-1", "generated-1", "task-1"}, got); diff != "" {
			t.Errorf("%s context (AppName, UserID, SessionID, TaskID) mismatch (-want +got):\n%s", name, diff)
		}
	}
	if eventCtx != agentCtx {
		t.Errorf("AfterEvent and AfterAgent got different contexts, want one per execution")
	}
}

// NewExecutor copies the interceptor list.
// Fails if: the slices.Clone in NewExecutor is dropped.
func TestNewExecutor_CopiesTheInterceptorList(t *testing.T) {
	aCalls, bCalls := 0, 0
	cfg := ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     newScriptedRun().provider(),
		ExecuteInterceptors: []ExecuteInterceptor{{AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
			aCalls++
			return final, nil
		}}},
	}
	executor := NewExecutor(cfg)
	cfg.ExecuteInterceptors[0] = ExecuteInterceptor{AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
		bCalls++
		return final, nil
	}}

	collect(t.Context(), executor, newHookRequest())

	if aCalls != 1 || bCalls != 0 {
		t.Errorf("calls of the configured hook, the later one = (%d, %d), want (1, 0)", aCalls, bCalls)
	}
}

// One executor serves concurrent executions with one shared interceptor, and each hook call sees its own execution.
// Fails if: per-run state (the filtered ADK event or the interceptor context) lives on the Executor.
func TestExecute_InterceptorsServeConcurrentExecutions(t *testing.T) {
	const n = 8
	var mu sync.Mutex
	var eventRecords, agentRecords []string
	run := newScriptedRun(textEvent("one"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		ExecuteInterceptors: []ExecuteInterceptor{{
			AfterEvent: func(ctx InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				mu.Lock()
				defer mu.Unlock()
				eventRecords = append(eventRecords, ctx.SessionID()+"/"+string(event.TaskInfo().TaskID))
				return []a2a.Event{event}, nil
			},
			AfterAgent: func(ctx InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				mu.Lock()
				defer mu.Unlock()
				agentRecords = append(agentRecords, ctx.SessionID())
				return final, nil
			},
		}},
	})

	var wg sync.WaitGroup
	for i := range n {
		wg.Go(func() {
			info := a2a.TaskInfo{TaskID: a2a.TaskID(fmt.Sprintf("task-%d", i)), ContextID: fmt.Sprintf("ctx-%d", i)}
			collect(t.Context(), executor, &a2asrv.ExecutorContext{
				TaskID:    info.TaskID,
				ContextID: info.ContextID,
				Message:   a2a.NewMessageForTask(a2a.MessageRoleUser, info, a2a.NewTextPart("hi")),
			})
		})
	}
	wg.Wait()

	wantEvent := []string{"ctx-0/task-0", "ctx-1/task-1", "ctx-2/task-2", "ctx-3/task-3", "ctx-4/task-4", "ctx-5/task-5", "ctx-6/task-6", "ctx-7/task-7"}
	wantAgent := []string{"ctx-0", "ctx-1", "ctx-2", "ctx-3", "ctx-4", "ctx-5", "ctx-6", "ctx-7"}
	slices.Sort(eventRecords)
	slices.Sort(agentRecords)
	if diff := cmp.Diff(wantEvent, eventRecords); diff != "" {
		t.Errorf("AfterEvent records (session/task) mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(wantAgent, agentRecords); diff != "" {
		t.Errorf("AfterAgent records (session) mismatch (-want +got):\n%s", diff)
	}
}

// Error and long-running detection read the ADK event before conversion, so a hook that drops the converted event
// leaves the final state alone.
// Fails if: the error or long-running recording is skipped, or moved after the chain, when the chain returns no
// event.
func TestExecute_DroppedEventDoesNotChangeFinalState(t *testing.T) {
	testCases := []struct {
		name      string
		event     *session.Event
		wantState string
		wantFinal func(t *testing.T, final *a2a.TaskStatusUpdateEvent)
	}{
		{
			name:      "error event",
			event:     &session.Event{Author: "test", LLMResponse: model.LLMResponse{ErrorCode: "E", ErrorMessage: "bad"}},
			wantState: "status:failed",
			wantFinal: func(t *testing.T, final *a2a.TaskStatusUpdateEvent) {
				if diff := cmp.Diff([]string{"bad"}, statusTexts(final)); diff != "" {
					t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
				}
			},
		},
		{
			name:      "long-running call",
			event:     longRunningCall("c1", "do_thing"),
			wantState: "status:input_required",
			wantFinal: func(t *testing.T, final *a2a.TaskStatusUpdateEvent) {
				if got := dataField(final.Status.Message.Parts[0], "id"); got != "c1" {
					t.Errorf("final message part 0 id = %v, want c1", got)
				}
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			hookCalls := 0
			run := newScriptedRun(tc.event)
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				ADKEventConverterProvider: converterProvider(func(*session.Event) ([]a2a.Event, error) {
					return []a2a.Event{a2a.NewStatusUpdateEvent(hookTask, a2a.TaskStateWorking, nil)}, nil
				}),
				ExecuteInterceptors: []ExecuteInterceptor{{AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
					hookCalls++
					return nil, nil
				}}},
			})

			res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

			if diff := cmp.Diff([]string{"task:submitted", "status:working", tc.wantState}, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			tc.wantFinal(t, lastStatus(t, res.events))
			if hookCalls != 1 {
				t.Errorf("hook calls = %d, want 1", hookCalls)
			}
		})
	}
}

// The partial-artifact reset is published only for an artifact of which the client received at least one update.
// Fails if: the reset is published when every update of its artifact was dropped (row a); the reset is suppressed as
// soon as one update of its artifact was dropped (row b).
func TestExecute_DroppedPartialUpdateIsNotReset(t *testing.T) {
	t.Run("every update dropped", func(t *testing.T) {
		run := newScriptedRun(ixPartialEvent("a"))
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider:     run.provider(),
			ExecuteInterceptors: []ExecuteInterceptor{{AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
				return nil, nil
			}}},
		})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

		if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:completed"}, describe(res.events)); diff != "" {
			t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("one update of a received artifact dropped", func(t *testing.T) {
		run := newScriptedRun(ixPartialEvent("a"), ixPartialEvent("b"), textEvent("ab"))
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider:     run.provider(),
			ExecuteInterceptors: []ExecuteInterceptor{{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				if ixText(event) == "b" {
					return nil, nil
				}
				return []a2a.Event{event}, nil
			}}},
		})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

		if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "artifact", "artifact", "status:completed"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		partial, final, reset := res.events[2].(*a2a.TaskArtifactUpdateEvent), res.events[3].(*a2a.TaskArtifactUpdateEvent), res.events[4].(*a2a.TaskArtifactUpdateEvent)
		if ixText(partial) != "a" || ixText(final) != "ab" {
			t.Errorf("artifact texts = (%q, %q), want (a, ab)", ixText(partial), ixText(final))
		}
		if !reset.LastChunk || reset.Artifact.ID != partial.Artifact.ID || reset.Artifact.ID == final.Artifact.ID {
			t.Errorf("event 4 = (LastChunk %v, ID %s), want the reset of the partial artifact %s", reset.LastChunk, reset.Artifact.ID, partial.Artifact.ID)
		}
	})
}

// Without an after-event hook the reset of a partial artifact is published whenever the artifact has one, also
// when AfterEventCallback fails on its first update.
// Fails if: the published-artifact check is applied to a run without an after-event hook.
func TestExecute_PartialResetIsKeptWithoutAfterEventHook(t *testing.T) {
	testCases := []struct {
		name         string
		interceptors []ExecuteInterceptor
	}{
		{name: "empty list", interceptors: []ExecuteInterceptor{}},
		{name: "before-agent hook only", interceptors: []ExecuteInterceptor{{BeforeAgent: ixIdentity}}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(ixPartialEvent("a"))
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				OutputMode:         OutputArtifactPerRun,
				AfterEventCallback: func(ExecutorContext, *session.Event, *a2a.TaskArtifactUpdateEvent) error {
					return errors.New("callback boom")
				},
				ExecuteInterceptors: tc.interceptors,
			})

			res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

			if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "status:failed"}, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if reset := res.events[2].(*a2a.TaskArtifactUpdateEvent); !reset.LastChunk {
				t.Errorf("event 2 LastChunk = false, want the partial-artifact reset")
			}
		})
	}
}

// With an AfterAgent hook the final status update is published as the hook returned it, outside the sink that adds
// ADKExtensionURI; the partial-artifact reset published just before it still carries the key at the moment it is
// yielded, so a consumer that writes each event as it arrives sends the key.
// Fails if: writeFinalTaskStatus does not add ADKExtensionURI to the partial-artifact reset before yielding it.
func TestExecute_PartialResetCarriesExtensionKeyWithAfterAgentHook(t *testing.T) {
	run := newScriptedRun(ixPartialEvent("a"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		ExecuteInterceptors: []ExecuteInterceptor{{AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
			return final, nil
		}}},
	})

	var events []a2a.Event
	var valuesWhenYielded []any
	for event, err := range executor.Execute(requestADKExtension(t.Context()), newHookRequest()) {
		if err != nil {
			t.Fatalf("Execute() error = %v, want none", err)
		}
		events = append(events, event)
		valuesWhenYielded = append(valuesWhenYielded, event.Meta()[ADKExtensionURI])
	}

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "artifact", "status:completed"}, describe(events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if reset := events[3].(*a2a.TaskArtifactUpdateEvent); !reset.LastChunk {
		t.Fatalf("event 3 LastChunk = false, want the partial-artifact reset")
	}
	if diff := cmp.Diff(map[string]any{"adk_agent_executor_v2": true}, valuesWhenYielded[3]); diff != "" {
		t.Errorf("partial-artifact reset extension value when yielded mismatch (-want +got):\n%s", diff)
	}
}

// AfterEventCallback receives the converted artifact update with ADKExtensionURI already set, and the update is
// published as the callback leaves it, so a callback that replaces the metadata removes the key.
// Fails if: the key is written after the callback runs, so the callback does not see it or the replaced metadata
// gets it back.
func TestExecute_AfterEventCallbackSeesExtensionKeyAndMayReplaceIt(t *testing.T) {
	var seen any
	run := newScriptedRun(textEvent("one"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		AfterEventCallback: func(_ ExecutorContext, _ *session.Event, processed *a2a.TaskArtifactUpdateEvent) error {
			seen = processed.Metadata[ADKExtensionURI]
			processed.Metadata = map[string]any{"replaced": true}
			return nil
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if len(res.errs) != 0 {
		t.Fatalf("Execute() errors = %v, want none", res.errs)
	}
	if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "status:completed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]any{"adk_agent_executor_v2": true}, seen); diff != "" {
		t.Errorf("extension value the callback saw mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]any{"replaced": true}, res.events[2].Meta()); diff != "" {
		t.Errorf("published artifact update metadata mismatch (-want +got):\n%s", diff)
	}
}
