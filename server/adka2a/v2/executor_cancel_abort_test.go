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

package adka2a_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

const (
	testAbortErrorCode = "INVOCATION_ABORTED"
	testAbortMessage   = "Invocation was aborted by client."
)

func isTestAbortEvent(ev *session.Event) bool {
	return ev != nil && ev.ErrorCode == testAbortErrorCode
}

type streamCase struct {
	name string
	mode adka2a.StreamMode
}

var bothStreams = []streamCase{
	{name: "legacy", mode: adka2a.StreamLegacy},
	{name: "new", mode: adka2a.StreamNew},
}

func newTaskExecContext(taskID a2a.TaskID, contextID string) *a2asrv.ExecutorContext {
	return &a2asrv.ExecutorContext{
		TaskID:    taskID,
		ContextID: contextID,
		Message:   a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("hello")),
	}
}

func newStubAgent(t *testing.T, name string) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{
		Name: name,
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatalf("agent.New(%q) error = %v", name, err)
	}
	return a
}

type plainFuncRunner struct {
	fn func(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error]
}

func (r *plainFuncRunner) Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error] {
	return r.fn(ctx, userID, sessionID, msg, cfg)
}

type abortableFuncRunner struct {
	runFn      func(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error]
	runAbortFn func(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, abort <-chan struct{}) iter.Seq2[*session.Event, error]
}

func (r *abortableFuncRunner) Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error] {
	return r.runFn(ctx, userID, sessionID, msg, cfg)
}

func (r *abortableFuncRunner) RunWithAbort(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, abort <-chan struct{}) iter.Seq2[*session.Event, error] {
	return r.runAbortFn(ctx, userID, sessionID, msg, cfg, abort)
}

func newRunnerProvider(t *testing.T, appName string, r adka2a.Runner) adka2a.RunnerProvider {
	t.Helper()
	cfg := adka2a.RunnerConfig{
		AppName:        appName,
		Agent:          newStubAgent(t, "worker"),
		SessionService: session.InMemoryService(),
	}
	return func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (adka2a.RunnerConfig, adka2a.Runner, error) {
		return cfg, r, nil
	}
}

func collectSeq(seq iter.Seq2[a2a.Event, error]) ([]a2a.Event, error) {
	var events []a2a.Event
	for ev, err := range seq {
		if err != nil {
			return events, err
		}
		events = append(events, ev)
	}
	return events, nil
}

func finalStatusUpdate(t *testing.T, events []a2a.Event) *a2a.TaskStatusUpdateEvent {
	t.Helper()
	for _, ev := range slices.Backward(events) {
		if u, ok := ev.(*a2a.TaskStatusUpdateEvent); ok {
			return u
		}
	}
	t.Fatalf("no TaskStatusUpdateEvent in %d events", len(events))
	return nil
}

func statusMessageText(u *a2a.TaskStatusUpdateEvent) string {
	if u == nil || u.Status.Message == nil {
		return ""
	}
	var parts []string
	for _, p := range u.Status.Message.Parts {
		if text := p.Text(); text != "" {
			parts = append(parts, text)
		}
	}
	return strings.Join(parts, "")
}

func waitSignal(t *testing.T, ch <-chan struct{}, label string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for %s", label)
	}
}

func TestExecutor_Cancel_WaitsForExecuteCleanup(t *testing.T) {
	for _, sc := range bothStreams {
		t.Run(sc.name, func(t *testing.T) {
			runStarted := make(chan struct{})
			afterEntered := make(chan struct{})
			releaseAfter := make(chan struct{})
			var firstRun atomic.Bool
			firstRun.Store(true)

			r := &plainFuncRunner{
				fn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						if firstRun.Swap(false) {
							close(runStarted)
							<-ctx.Done()
							yield(nil, ctx.Err())
							return
						}
						yield(&session.Event{
							Author: "worker",
							LLMResponse: model.LLMResponse{
								Content: genai.NewContentFromText("done", genai.RoleModel),
							},
						}, nil)
					}
				},
			}

			var gated atomic.Bool
			gated.Store(true)
			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:         sc.mode,
				RunnerProvider: newRunnerProvider(t, "app", r),
				AfterExecuteCallback: func(_ adka2a.ExecutorContext, _ *a2a.TaskStatusUpdateEvent, _ error) error {
					if gated.Swap(false) {
						close(afterEntered)
						<-releaseAfter
					}
					return nil
				},
			})

			taskID := a2a.TaskID("task-wait-cleanup")
			reqCtx := newTaskExecContext(taskID, "ctx-wait-cleanup")

			execDone := make(chan struct{})
			var execEvents []a2a.Event
			var execErr error
			go func() {
				defer close(execDone)
				execEvents, execErr = collectSeq(executor.Execute(t.Context(), reqCtx))
			}()

			waitSignal(t, runStarted, "runner start")

			cancelDone := make(chan struct{})
			var cancelEvents []a2a.Event
			var cancelErr error
			go func() {
				defer close(cancelDone)
				cancelEvents, cancelErr = collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
					TaskID:    taskID,
					ContextID: "ctx-wait-cleanup",
				}))
			}()

			waitSignal(t, afterEntered, "AfterExecuteCallback entry")

			select {
			case <-cancelDone:
				t.Fatal("Cancel() returned before Execute cleanup finished")
			case <-time.After(30 * time.Millisecond):
			}

			close(releaseAfter)
			waitSignal(t, cancelDone, "Cancel completion")
			waitSignal(t, execDone, "Execute completion")

			if execErr != nil {
				t.Fatalf("Execute() error = %v, want nil", execErr)
			}
			if got := finalStatusUpdate(t, execEvents).Status.State; got != a2a.TaskStateCanceled {
				t.Fatalf("Execute() final state = %s, want %s", got, a2a.TaskStateCanceled)
			}
			if cancelErr != nil {
				t.Fatalf("Cancel() error = %v, want nil", cancelErr)
			}
			if len(cancelEvents) != 0 {
				t.Fatalf("Cancel() yielded %d events, want 0 (duplicate suppressed)", len(cancelEvents))
			}

			// Reusing the same TaskID after cleanup must succeed.
			reuseEvents, reuseErr := collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-wait-cleanup-2")))
			if reuseErr != nil {
				t.Fatalf("second Execute() error = %v, want nil", reuseErr)
			}
			if got := finalStatusUpdate(t, reuseEvents).Status.State; got != a2a.TaskStateCompleted {
				t.Fatalf("second Execute() final state = %s, want %s", got, a2a.TaskStateCompleted)
			}
		})
	}
}

func TestExecutor_Cancel_ContextCanceledWhileWaiting(t *testing.T) {
	runStarted := make(chan struct{})
	abortObserved := make(chan struct{})
	releaseExec := make(chan struct{})

	r := &abortableFuncRunner{
		runFn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
			t.Error("unexpected call to Run instead of RunWithAbort")
			return func(func(*session.Event, error) bool) {}
		},
		runAbortFn: func(_ context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig, abort <-chan struct{}) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {
				close(runStarted)
				<-abort
				close(abortObserved)
				<-releaseExec
			}
		},
	}

	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		Stream:         adka2a.StreamNew,
		RunnerProvider: newRunnerProvider(t, "app", r),
	})

	taskID := a2a.TaskID("task-cancel-ctx")
	execDone := make(chan struct{})
	var execEvents []a2a.Event
	var execErr error
	go func() {
		defer close(execDone)
		execEvents, execErr = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
	}()

	waitSignal(t, runStarted, "runner start")

	cancelCtx, stopCancel := context.WithCancel(t.Context())
	cancelDone := make(chan struct{})
	var cancelEvents []a2a.Event
	var cancelErr error
	go func() {
		defer close(cancelDone)
		cancelEvents, cancelErr = collectSeq(executor.Cancel(cancelCtx, &a2asrv.ExecutorContext{
			TaskID:    taskID,
			ContextID: "ctx-1",
		}))
	}()

	waitSignal(t, abortObserved, "abort signal observed")
	stopCancel()
	waitSignal(t, cancelDone, "Cancel return after ctx cancel")

	if !errors.Is(cancelErr, context.Canceled) {
		t.Fatalf("Cancel() error = %v, want %v", cancelErr, context.Canceled)
	}
	if len(cancelEvents) != 0 {
		t.Fatalf("Cancel() yielded %d events on canceled ctx, want 0", len(cancelEvents))
	}

	close(releaseExec)
	waitSignal(t, execDone, "Execute completion")
	if execErr != nil {
		t.Fatalf("Execute() error = %v, want nil", execErr)
	}
	if got := finalStatusUpdate(t, execEvents).Status.State; got != a2a.TaskStateCanceled {
		t.Fatalf("Execute() final state = %s, want %s", got, a2a.TaskStateCanceled)
	}
}

func TestExecutor_Cancel_NilContextReturnsInvalidParams(t *testing.T) {
	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{})
	events, err := collectSeq(executor.Cancel(t.Context(), nil))
	if !errors.Is(err, a2a.ErrInvalidParams) {
		t.Fatalf("Cancel(nil) error = %v, want ErrInvalidParams", err)
	}
	if !strings.Contains(err.Error(), "A2A cancellation must have a task ID") {
		t.Fatalf("Cancel(nil) error = %q, want substring %q", err.Error(), "A2A cancellation must have a task ID")
	}
	if len(events) != 0 {
		t.Fatalf("Cancel(nil) yielded %d events, want 0", len(events))
	}
}

func TestExecutor_Cancel_EmitsBareCanceledWhenExecuteDidNotEmitCanceled(t *testing.T) {
	causes := []struct {
		name           string
		afterAgent     func(adka2a.InterceptorContext, *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error)
		afterExecute   adka2a.AfterExecuteCallback
		runnerErrAfter error
	}{
		{
			name: "after_agent_rewrites_final_state",
			afterAgent: func(_ adka2a.InterceptorContext, ev *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				ev.Status.State = a2a.TaskStateCompleted
				return ev, nil
			},
		},
		{
			name: "after_execute_callback_errors",
			afterExecute: func(adka2a.ExecutorContext, *a2a.TaskStatusUpdateEvent, error) error {
				return errors.New("after execute boom")
			},
		},
		{
			name:           "runner_returns_non_cancel_error_after_abort",
			runnerErrAfter: errors.New("boom"),
		},
	}

	for _, sc := range bothStreams {
		for _, tc := range causes {
			t.Run(sc.name+"/"+tc.name, func(t *testing.T) {
				runStarted := make(chan struct{})
				r := &plainFuncRunner{
					fn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {
							close(runStarted)
							<-ctx.Done()
							if tc.runnerErrAfter != nil {
								yield(nil, tc.runnerErrAfter)
								return
							}
							yield(nil, ctx.Err())
						}
					},
				}

				cfg := adka2a.ExecutorConfig{
					Stream:               sc.mode,
					RunnerProvider:       newRunnerProvider(t, "app", r),
					AfterExecuteCallback: tc.afterExecute,
				}
				if tc.afterAgent != nil {
					cfg.ExecuteInterceptors = []adka2a.ExecuteInterceptor{{AfterAgent: tc.afterAgent}}
				}
				executor := adka2a.NewExecutor(cfg)
				taskID := a2a.TaskID("task-fallback-" + sc.name + "-" + tc.name)

				execDone := make(chan struct{})
				go func() {
					defer close(execDone)
					_, _ = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
				}()

				waitSignal(t, runStarted, "runner start")

				cancelEvents, cancelErr := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
					TaskID:    taskID,
					ContextID: "ctx-1",
				}))
				waitSignal(t, execDone, "Execute completion")

				if cancelErr != nil {
					t.Fatalf("Cancel() error = %v, want nil", cancelErr)
				}
				if len(cancelEvents) != 1 {
					t.Fatalf("Cancel() yielded %d events, want 1", len(cancelEvents))
				}
				u, ok := cancelEvents[0].(*a2a.TaskStatusUpdateEvent)
				if !ok {
					t.Fatalf("Cancel() event type = %T, want *a2a.TaskStatusUpdateEvent", cancelEvents[0])
				}
				if u.Status.State != a2a.TaskStateCanceled {
					t.Fatalf("Cancel() state = %s, want %s", u.Status.State, a2a.TaskStateCanceled)
				}
				if u.Status.Message != nil {
					t.Fatalf("Cancel() message = %v, want nil", u.Status.Message)
				}
				if u.Metadata != nil {
					t.Fatalf("Cancel() metadata = %v, want nil", u.Metadata)
				}
			})
		}
	}
}

func TestExecutor_Cancel_BeforeRunnerStartsSkipsRunner(t *testing.T) {
	for _, sc := range bothStreams {
		t.Run(sc.name, func(t *testing.T) {
			inConverter := make(chan struct{})
			releaseConverter := make(chan struct{})
			var runnerCalls atomic.Int32

			r := &plainFuncRunner{
				fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
					runnerCalls.Add(1)
					return func(func(*session.Event, error) bool) {}
				},
			}

			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:         sc.mode,
				RunnerProvider: newRunnerProvider(t, "app", r),
				RequestConverter: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext, partConverter adka2a.A2APartConverter) (adka2a.RunRequest, error) {
					close(inConverter)
					<-releaseConverter
					return adka2a.DefaultRequestConverter(agent.RunConfig{})(ctx, reqCtx, partConverter)
				},
			})

			taskID := a2a.TaskID("task-pre-runner-" + sc.name)
			execDone := make(chan struct{})
			var execEvents []a2a.Event
			var execErr error
			go func() {
				defer close(execDone)
				execEvents, execErr = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
			}()

			waitSignal(t, inConverter, "RequestConverter entry")

			cancelDone := make(chan struct{})
			var cancelEvents []a2a.Event
			var cancelErr error
			go func() {
				defer close(cancelDone)
				cancelEvents, cancelErr = collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
					TaskID:    taskID,
					ContextID: "ctx-1",
				}))
			}()

			// Let Cancel register the abort before releasing RequestConverter.
			time.Sleep(25 * time.Millisecond)
			close(releaseConverter)

			waitSignal(t, cancelDone, "Cancel completion")
			waitSignal(t, execDone, "Execute completion")

			if runnerCalls.Load() != 0 {
				t.Fatalf("runner calls = %d, want 0", runnerCalls.Load())
			}
			if execErr != nil {
				t.Fatalf("Execute() error = %v, want nil", execErr)
			}
			final := finalStatusUpdate(t, execEvents)
			if final.Status.State != a2a.TaskStateCanceled {
				t.Fatalf("Execute() final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
			}
			if final.Status.Message != nil {
				t.Fatalf("Execute() final message = %v, want nil", final.Status.Message)
			}
			if cancelErr != nil {
				t.Fatalf("Cancel() error = %v, want nil", cancelErr)
			}
			if len(cancelEvents) != 0 {
				t.Fatalf("Cancel() yielded %d events, want 0", len(cancelEvents))
			}
		})
	}
}

func TestExecutor_Cancel_PlainRunnerStopsAndEndsCanceled(t *testing.T) {
	for _, sc := range bothStreams {
		t.Run(sc.name, func(t *testing.T) {
			runStarted := make(chan struct{})
			var observedCtxErr error

			r := &plainFuncRunner{
				fn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						close(runStarted)
						<-ctx.Done()
						observedCtxErr = ctx.Err()
						yield(nil, observedCtxErr)
					}
				},
			}

			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:         sc.mode,
				RunnerProvider: newRunnerProvider(t, "app", r),
			})

			taskID := a2a.TaskID("task-plain-runner-" + sc.name)
			execDone := make(chan struct{})
			var execEvents []a2a.Event
			var execErr error
			go func() {
				defer close(execDone)
				execEvents, execErr = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
			}()

			waitSignal(t, runStarted, "plain runner start")

			cancelEvents, cancelErr := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
				TaskID:    taskID,
				ContextID: "ctx-1",
			}))
			waitSignal(t, execDone, "Execute completion")

			if !errors.Is(observedCtxErr, context.Canceled) {
				t.Fatalf("runner ctx.Err() = %v, want %v", observedCtxErr, context.Canceled)
			}
			if execErr != nil {
				t.Fatalf("Execute() error = %v, want nil", execErr)
			}
			final := finalStatusUpdate(t, execEvents)
			if final.Status.State != a2a.TaskStateCanceled {
				t.Fatalf("Execute() final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
			}
			if final.Status.Message != nil {
				t.Fatalf("Execute() final message = %v, want nil", final.Status.Message)
			}
			if cancelErr != nil {
				t.Fatalf("Cancel() error = %v, want nil", cancelErr)
			}
			if len(cancelEvents) != 0 {
				t.Fatalf("Cancel() yielded %d events, want 0", len(cancelEvents))
			}
		})
	}
}

func TestExecutor_Cancel_CustomAbortableRunnerReceivesAbortChannel(t *testing.T) {
	for _, sc := range bothStreams {
		t.Run(sc.name, func(t *testing.T) {
			runStarted := make(chan struct{})
			var runCalls, runWithAbortCalls atomic.Int32
			var ctxErrAtStart error

			r := &abortableFuncRunner{
				runFn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
					runCalls.Add(1)
					return func(func(*session.Event, error) bool) {}
				},
				runAbortFn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig, abort <-chan struct{}) iter.Seq2[*session.Event, error] {
					runWithAbortCalls.Add(1)
					ctxErrAtStart = ctx.Err()
					return func(yield func(*session.Event, error) bool) {
						close(runStarted)
						<-abort
						yield(&session.Event{
							Author: "worker",
							LLMResponse: model.LLMResponse{
								ErrorCode:    testAbortErrorCode,
								ErrorMessage: "custom abort",
							},
						}, nil)
					}
				},
			}

			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:         sc.mode,
				RunnerProvider: newRunnerProvider(t, "app", r),
			})

			taskID := a2a.TaskID("task-custom-abortable-" + sc.name)
			execDone := make(chan struct{})
			var execEvents []a2a.Event
			var execErr error
			go func() {
				defer close(execDone)
				execEvents, execErr = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
			}()

			waitSignal(t, runStarted, "RunWithAbort start")

			cancelEvents, cancelErr := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
				TaskID:    taskID,
				ContextID: "ctx-1",
			}))
			waitSignal(t, execDone, "Execute completion")

			if runCalls.Load() != 0 || runWithAbortCalls.Load() != 1 {
				t.Fatalf("calls: Run=%d RunWithAbort=%d, want 0 and 1", runCalls.Load(), runWithAbortCalls.Load())
			}
			if ctxErrAtStart != nil {
				t.Fatalf("RunWithAbort ctx.Err() = %v, want nil", ctxErrAtStart)
			}
			if execErr != nil {
				t.Fatalf("Execute() error = %v, want nil", execErr)
			}
			final := finalStatusUpdate(t, execEvents)
			if final.Status.State != a2a.TaskStateCanceled {
				t.Fatalf("Execute() final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
			}
			if got := statusMessageText(final); got != "custom abort" {
				t.Fatalf("Execute() final text = %q, want %q", got, "custom abort")
			}
			if cancelErr != nil || len(cancelEvents) != 0 {
				t.Fatalf("Cancel() = (%d events, %v), want (0, nil)", len(cancelEvents), cancelErr)
			}
		})
	}
}

type singleToolCallModel struct {
	toolName string
	called   atomic.Bool
}

func (m *singleToolCallModel) Name() string { return "stub-model" }

func (m *singleToolCallModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *singleToolCallModel) GenerateContent(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if m.called.CompareAndSwap(false, true) {
			yield(&model.LLMResponse{
				Content: &genai.Content{
					Role: genai.RoleModel,
					Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							ID:   "fc-1",
							Name: m.toolName,
							Args: map[string]any{},
						},
					}},
				},
			}, nil)
			return
		}
		yield(&model.LLMResponse{
			Content: genai.NewContentFromText("after tool", genai.RoleModel),
		}, nil)
	}
}

func TestExecutor_Execute_ExternalTransportCancelSealsWithoutStatus(t *testing.T) {
	type slowArgs struct{}
	type slowResult struct {
		Status string `json:"status"`
	}

	for _, sc := range bothStreams {
		t.Run(sc.name+"/mid_tool_transport_cancel", func(t *testing.T) {
			toolStarted := make(chan struct{})
			var toolCanceled atomic.Int32

			slowTool, err := functiontool.New(functiontool.Config{
				Name:        "slow_tool",
				Description: "Blocks until canceled.",
			}, func(ctx agent.Context, _ slowArgs) (slowResult, error) {
				close(toolStarted)
				<-ctx.Done()
				toolCanceled.Add(1)
				return slowResult{}, ctx.Err()
			})
			if err != nil {
				t.Fatalf("functiontool.New() error = %v", err)
			}

			a, err := llmagent.New(llmagent.Config{
				Name:  "cancel_agent",
				Model: &singleToolCallModel{toolName: "slow_tool"},
				Tools: []tool.Tool{slowTool},
			})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}

			sessionService := session.InMemoryService()
			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream: sc.mode,
				RunnerConfig: runner.Config{
					AppName:        "app",
					Agent:          a,
					SessionService: sessionService,
				},
			})

			execCtx, cancelExec := context.WithCancel(t.Context())
			defer cancelExec()
			taskID := a2a.TaskID("task-transport-" + sc.name)
			contextID := "ctx-transport-" + sc.name

			execDone := make(chan struct{})
			var execEvents []a2a.Event
			var execErr error
			go func() {
				defer close(execDone)
				execEvents, execErr = collectSeq(executor.Execute(execCtx, newTaskExecContext(taskID, contextID)))
			}()

			waitSignal(t, toolStarted, "slow_tool start")
			cancelExec()
			waitSignal(t, execDone, "Execute return after transport cancel")

			if !errors.Is(execErr, context.Canceled) {
				t.Fatalf("Execute() error = %v, want %v", execErr, context.Canceled)
			}
			if toolCanceled.Load() != 1 {
				t.Fatalf("toolCanceled = %d, want 1", toolCanceled.Load())
			}
			for _, ev := range execEvents {
				if u, ok := ev.(*a2a.TaskStatusUpdateEvent); ok {
					if u.Status.State == a2a.TaskStateFailed || u.Status.State == a2a.TaskStateCanceled {
						t.Fatalf("Execute() emitted %s status update on transport cancel, want none", u.Status.State)
					}
				}
			}

			// Task must be unregistered: an idle Cancel returns immediately with 1 bare TaskStateCanceled.
			idleEvents, idleErr := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
				TaskID:    taskID,
				ContextID: contextID,
			}))
			if idleErr != nil {
				t.Fatalf("idle Cancel() error = %v, want nil", idleErr)
			}
			if len(idleEvents) != 1 || finalStatusUpdate(t, idleEvents).Status.State != a2a.TaskStateCanceled {
				t.Fatalf("idle Cancel() = %v, want 1 TaskStateCanceled", idleEvents)
			}
		})

		t.Run(sc.name+"/abortable_runner_ctx_stays_uncanceled_on_transport_cancel", func(t *testing.T) {
			runStarted := make(chan struct{})
			var runnerCtxErrAfterAbort error
			r := &abortableFuncRunner{
				runFn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
					t.Error("unexpected call to Run instead of RunWithAbort")
					return func(func(*session.Event, error) bool) {}
				},
				runAbortFn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig, abort <-chan struct{}) iter.Seq2[*session.Event, error] {
					return func(func(*session.Event, error) bool) {
						close(runStarted)
						<-abort
						runnerCtxErrAfterAbort = ctx.Err()
					}
				},
			}

			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:         sc.mode,
				RunnerProvider: newRunnerProvider(t, "app", r),
			})

			execCtx, cancelExec := context.WithCancel(t.Context())
			defer cancelExec()
			taskID := a2a.TaskID("task-transport-uncanceled-" + sc.name)

			execDone := make(chan struct{})
			var execErr error
			go func() {
				defer close(execDone)
				_, execErr = collectSeq(executor.Execute(execCtx, newTaskExecContext(taskID, "ctx-uncanceled")))
			}()

			waitSignal(t, runStarted, "RunWithAbort start")
			cancelExec()
			waitSignal(t, execDone, "Execute completion")

			if !errors.Is(execErr, context.Canceled) {
				t.Fatalf("Execute() error = %v, want %v", execErr, context.Canceled)
			}
			if runnerCtxErrAfterAbort != nil {
				t.Fatalf("RunWithAbort ctx.Err() after transport cancel = %v, want nil (context.WithoutCancel)", runnerCtxErrAfterAbort)
			}
		})

		t.Run(sc.name+"/already_canceled_before_runner_starts", func(t *testing.T) {
			execCtx, cancelExec := context.WithCancel(t.Context())
			defer cancelExec()
			var runnerCalls atomic.Int32
			r := &plainFuncRunner{
				fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
					runnerCalls.Add(1)
					return func(func(*session.Event, error) bool) {}
				},
			}

			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:         sc.mode,
				RunnerProvider: newRunnerProvider(t, "app", r),
				BeforeExecuteCallback: func(ctx context.Context, _ *a2asrv.ExecutorContext) (context.Context, error) {
					return ctx, nil
				},
				RequestConverter: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext, partConverter adka2a.A2APartConverter) (adka2a.RunRequest, error) {
					res, err := adka2a.DefaultRequestConverter(agent.RunConfig{})(ctx, reqCtx, partConverter)
					if err != nil {
						return res, err
					}
					return res, nil
				},
			})

			// Cancel right after working status is yielded, right before consumeRunnerWithAbort starts.
			taskID := a2a.TaskID("task-pre-canceled-" + sc.name)
			var execEvents []a2a.Event
			var execErr error
			for ev, err := range executor.Execute(execCtx, newTaskExecContext(taskID, "ctx-pre-cancel")) {
				if err != nil {
					execErr = err
					break
				}
				execEvents = append(execEvents, ev)
				if u, ok := ev.(*a2a.TaskStatusUpdateEvent); ok && u.Status.State == a2a.TaskStateWorking {
					cancelExec()
				}
			}

			if !errors.Is(execErr, context.Canceled) {
				t.Fatalf("Execute() error = %v, want %v", execErr, context.Canceled)
			}
			if runnerCalls.Load() != 0 {
				t.Fatalf("runnerCalls = %d, want 0", runnerCalls.Load())
			}
			for _, ev := range execEvents {
				if u, ok := ev.(*a2a.TaskStatusUpdateEvent); ok {
					if u.Status.State == a2a.TaskStateFailed || u.Status.State == a2a.TaskStateCanceled {
						t.Fatalf("Execute() emitted %s on pre-canceled ctx, want none", u.Status.State)
					}
				}
			}
		})

		t.Run(sc.name+"/mid_loop_external_cancel_triggers_sync_abort_and_drops_late_event", func(t *testing.T) {
			execCtx, cancelExec := context.WithCancel(t.Context())
			defer cancelExec()

			var abortClosedOnDefer atomic.Bool
			var lateYieldAccepted atomic.Bool
			r := &abortableFuncRunner{
				runFn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
					t.Error("unexpected call to Run instead of RunWithAbort")
					return func(func(*session.Event, error) bool) {}
				},
				runAbortFn: func(_ context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig, abort <-chan struct{}) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						defer func() {
							select {
							case <-abort:
								abortClosedOnDefer.Store(true)
							default:
							}
						}()
						cancelExec()
						if yield(&session.Event{
							ID:           "ev-late",
							InvocationID: "inv-late",
							Author:       "worker",
							LLMResponse: model.LLMResponse{
								Content: genai.NewContentFromText("late output after cancel", genai.RoleModel),
							},
						}, nil) {
							lateYieldAccepted.Store(true)
						}
					}
				},
			}

			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:         sc.mode,
				RunnerProvider: newRunnerProvider(t, "app", r),
			})

			taskID := a2a.TaskID("task-mid-loop-cancel-" + sc.name)
			execEvents, execErr := collectSeq(executor.Execute(execCtx, newTaskExecContext(taskID, "ctx-mid-loop")))
			if !errors.Is(execErr, context.Canceled) {
				t.Fatalf("Execute() error = %v, want %v", execErr, context.Canceled)
			}
			if !abortClosedOnDefer.Load() {
				t.Fatal("abort channel was not closed synchronously before iterator defer ran")
			}
			if lateYieldAccepted.Load() {
				t.Fatal("yield returned true for late event after external ctx cancel, want false")
			}
			for _, ev := range execEvents {
				if _, ok := ev.(*a2a.TaskArtifactUpdateEvent); ok {
					t.Fatal("Execute() emitted late TaskArtifactUpdateEvent after transport cancel, want none")
				}
				if u, ok := ev.(*a2a.TaskStatusUpdateEvent); ok {
					if u.Status.State == a2a.TaskStateFailed || u.Status.State == a2a.TaskStateCanceled || u.Status.State == a2a.TaskStateCompleted {
						t.Fatalf("Execute() emitted terminal %s status update after transport cancel, want none", u.Status.State)
					}
					if got := statusMessageText(u); got != "" {
						t.Fatalf("Execute() emitted late status text %q after transport cancel, want none", got)
					}
				}
			}
		})
	}
}

func TestExecutor_Legacy_AbortedWithoutEventSuppressesArtifactAndMessage(t *testing.T) {
	t.Run("cancel_without_abort_event", func(t *testing.T) {
		workingEmitted := make(chan struct{})
		r := &plainFuncRunner{
			fn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					if !yield(&session.Event{
						ID:           "ev-1",
						InvocationID: "inv-1",
						Author:       "worker",
						LLMResponse: model.LLMResponse{
							Content: genai.NewContentFromText("partial answer", genai.RoleModel),
						},
					}, nil) {
						return
					}
					close(workingEmitted)
					<-ctx.Done()
					yield(nil, ctx.Err())
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamLegacy,
			RunnerProvider: newRunnerProvider(t, "app", r),
		})

		taskID := a2a.TaskID("task-legacy-abort-no-event")
		execDone := make(chan struct{})
		var execEvents []a2a.Event
		var execErr error
		go func() {
			defer close(execDone)
			execEvents, execErr = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
		}()

		waitSignal(t, workingEmitted, "working event emitted")
		cancelEvents, cancelErr := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
			TaskID:    taskID,
			ContextID: "ctx-1",
		}))
		waitSignal(t, execDone, "Execute completion")

		if execErr != nil {
			t.Fatalf("Execute() error = %v, want nil", execErr)
		}
		if cancelErr != nil || len(cancelEvents) != 0 {
			t.Fatalf("Cancel() = (%d events, %v), want (0, nil)", len(cancelEvents), cancelErr)
		}
		for _, ev := range execEvents {
			if _, ok := ev.(*a2a.TaskArtifactUpdateEvent); ok {
				t.Fatalf("Execute() emitted a TaskArtifactUpdateEvent on aborted run, want 0")
			}
		}
		final := finalStatusUpdate(t, execEvents)
		if final.Status.State != a2a.TaskStateCanceled {
			t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
		}
		if final.Status.Message != nil {
			t.Fatalf("final message = %v, want nil", final.Status.Message)
		}
		if got := final.Metadata["adk_app_name"]; got != "app" {
			t.Errorf("adk_app_name = %v, want %q", got, "app")
		}
		if got := final.Metadata["adk_invocation_id"]; got != "inv-1" {
			t.Errorf("adk_invocation_id = %v, want %q", got, "inv-1")
		}
		if got := final.Metadata["adk_author"]; got != "worker" {
			t.Errorf("adk_author = %v, want %q", got, "worker")
		}
		if got := final.Metadata["adk_event_id"]; got != "ev-1" {
			t.Errorf("adk_event_id = %v, want %q", got, "ev-1")
		}
	})

	t.Run("after_event_drops_abort_update", func(t *testing.T) {
		var droppedAbort atomic.Int32
		r := &plainFuncRunner{
			fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					if !yield(&session.Event{
						ID:           "ev-1",
						InvocationID: "inv-1",
						Author:       "worker",
						LLMResponse: model.LLMResponse{
							Content: genai.NewContentFromText("partial answer", genai.RoleModel),
						},
					}, nil) {
						return
					}
					yield(&session.Event{
						ID:           "ev-abort",
						InvocationID: "inv-1",
						Author:       "worker",
						LLMResponse: model.LLMResponse{
							ErrorCode:    testAbortErrorCode,
							ErrorMessage: testAbortMessage,
						},
					}, nil)
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamLegacy,
			RunnerProvider: newRunnerProvider(t, "app", r),
			ExecuteInterceptors: []adka2a.ExecuteInterceptor{{
				AfterEvent: func(_ adka2a.InterceptorContext, ev a2a.Event, adkEvent *session.Event) ([]a2a.Event, error) {
					if isTestAbortEvent(adkEvent) {
						droppedAbort.Add(1)
						return nil, nil
					}
					return []a2a.Event{ev}, nil
				},
			}},
		})

		execEvents, execErr := collectSeq(executor.Execute(t.Context(), newTaskExecContext("task-legacy-dropped-abort", "ctx-1")))
		if execErr != nil {
			t.Fatalf("Execute() error = %v, want nil", execErr)
		}
		if droppedAbort.Load() != 1 {
			t.Fatalf("droppedAbort = %d, want 1", droppedAbort.Load())
		}
		for _, ev := range execEvents {
			if _, ok := ev.(*a2a.TaskArtifactUpdateEvent); ok {
				t.Fatal("Execute() emitted a TaskArtifactUpdateEvent after dropped abort event, want 0")
			}
		}
		final := finalStatusUpdate(t, execEvents)
		if final.Status.State != a2a.TaskStateCanceled {
			t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
		}
		if final.Status.Message != nil {
			t.Fatalf("final message = %v, want nil", final.Status.Message)
		}
	})
}

func TestExecutor_Legacy_InvocationAbortedWithContentPreservesErrorMessage(t *testing.T) {
	r := &plainFuncRunner{
		fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				yield(&session.Event{
					ID:           "ev-seal",
					InvocationID: "inv-seal",
					Author:       "worker",
					LLMResponse: model.LLMResponse{
						ErrorCode:    testAbortErrorCode,
						ErrorMessage: testAbortMessage,
						Content: &genai.Content{
							Role: genai.RoleUser,
							Parts: []*genai.Part{{
								FunctionResponse: &genai.FunctionResponse{
									ID:       "fc-1",
									Name:     "slow_tool",
									Response: map[string]any{"error": testAbortMessage},
								},
							}},
						},
					},
				}, nil)
			}
		},
	}

	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		Stream:         adka2a.StreamLegacy,
		RunnerProvider: newRunnerProvider(t, "app", r),
	})

	events, err := collectSeq(executor.Execute(t.Context(), newTaskExecContext("task-legacy-seal", "ctx-1")))
	if err != nil {
		t.Fatalf("Execute() error = %v, want nil", err)
	}
	var statusUpdates []*a2a.TaskStatusUpdateEvent
	for _, ev := range events {
		if u, ok := ev.(*a2a.TaskStatusUpdateEvent); ok {
			statusUpdates = append(statusUpdates, u)
		}
	}
	if len(statusUpdates) < 3 {
		t.Fatalf("status updates = %d, want at least 3 (working + 2 intermediate + final)", len(statusUpdates))
	}
	for i, u := range statusUpdates[:len(statusUpdates)-1] {
		if u.Status.State != a2a.TaskStateWorking {
			t.Errorf("intermediate status[%d] = %s, want %s", i, u.Status.State, a2a.TaskStateWorking)
		}
	}
	final := statusUpdates[len(statusUpdates)-1]
	if final.Status.State != a2a.TaskStateCanceled {
		t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
	}
	if got := statusMessageText(final); got != testAbortMessage {
		t.Fatalf("final message text = %q, want %q", got, testAbortMessage)
	}
}

func TestExecutor_Legacy_CustomConverterCanceledViaMessageMetaOrState(t *testing.T) {
	tests := []struct {
		name           string
		converter      adka2a.LegacyEventConverter
		wantText       string
		wantNilMessage bool
	}{
		{
			name: "direct_canceled_followed_by_auth_and_input_required",
			converter: func(ctx adka2a.InterceptorContext, _ *session.Event, _ adka2a.GenAIPartConverter) ([]a2a.Event, error) {
				req := ctx.RequestContext()
				return []a2a.Event{
					a2a.NewStatusUpdateEvent(req, a2a.TaskStateCanceled, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("canceled msg"))),
					a2a.NewStatusUpdateEvent(req, a2a.TaskStateAuthRequired, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("auth msg"))),
					a2a.NewStatusUpdateEvent(req, a2a.TaskStateInputRequired, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("input msg"))),
				}, nil
			},
			wantText: "canceled msg",
		},
		{
			name: "failed_with_error_code_on_message_metadata_only",
			converter: func(ctx adka2a.InterceptorContext, _ *session.Event, _ adka2a.GenAIPartConverter) ([]a2a.Event, error) {
				req := ctx.RequestContext()
				msg := a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("canceled msg"))
				msg.Metadata = map[string]any{adka2a.ToA2AMetaKey("error_code"): testAbortErrorCode}
				return []a2a.Event{
					a2a.NewStatusUpdateEvent(req, a2a.TaskStateFailed, msg),
				}, nil
			},
			wantText: "canceled msg",
		},
		{
			name: "failed_with_error_code_on_event_metadata_only_nil_message",
			converter: func(ctx adka2a.InterceptorContext, _ *session.Event, _ adka2a.GenAIPartConverter) ([]a2a.Event, error) {
				req := ctx.RequestContext()
				u := a2a.NewStatusUpdateEvent(req, a2a.TaskStateFailed, nil)
				u.Metadata = map[string]any{adka2a.ToA2AMetaKey("error_code"): testAbortErrorCode}
				return []a2a.Event{u}, nil
			},
			wantNilMessage: true,
		},
		{
			name: "auth_required_followed_by_canceled",
			converter: func(ctx adka2a.InterceptorContext, _ *session.Event, _ adka2a.GenAIPartConverter) ([]a2a.Event, error) {
				req := ctx.RequestContext()
				return []a2a.Event{
					a2a.NewStatusUpdateEvent(req, a2a.TaskStateAuthRequired, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("auth msg"))),
					a2a.NewStatusUpdateEvent(req, a2a.TaskStateCanceled, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("canceled msg"))),
				}, nil
			},
			wantText: "canceled msg",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r := &plainFuncRunner{
				fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						yield(&session.Event{Author: "worker"}, nil)
					}
				},
			}

			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:               adka2a.StreamLegacy,
				RunnerProvider:       newRunnerProvider(t, "app", r),
				LegacyEventConverter: tc.converter,
			})

			events, err := collectSeq(executor.Execute(t.Context(), newTaskExecContext(a2a.TaskID("task-custom-legacy-"+tc.name), "ctx-1")))
			if err != nil {
				t.Fatalf("Execute() error = %v, want nil", err)
			}
			var updates []*a2a.TaskStatusUpdateEvent
			for _, ev := range events {
				if u, ok := ev.(*a2a.TaskStatusUpdateEvent); ok {
					updates = append(updates, u)
				}
			}
			for i, u := range updates[:len(updates)-1] {
				if u.Status.State != a2a.TaskStateWorking {
					t.Errorf("intermediate status[%d] = %s, want %s", i, u.Status.State, a2a.TaskStateWorking)
				}
			}
			final := updates[len(updates)-1]
			if final.Status.State != a2a.TaskStateCanceled {
				t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
			}
			if tc.wantNilMessage {
				if final.Status.Message != nil {
					t.Fatalf("final message = %v, want nil", final.Status.Message)
				}
			} else if got := statusMessageText(final); got != tc.wantText {
				t.Fatalf("final text = %q, want %q", got, tc.wantText)
			}
		})
	}
}

func TestExecutor_New_InvocationAbortedSkipsConverterAndAfterEvent(t *testing.T) {
	for _, useCustomConverter := range []bool{false, true} {
		name := "default_converter"
		if useCustomConverter {
			name = "custom_converter"
		}
		t.Run(name, func(t *testing.T) {
			var converterCalls, afterEventCalls, afterEventCallbackCalls, afterAgentCalls atomic.Int32
			var afterAgentState a2a.TaskState

			r := &plainFuncRunner{
				fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						yield(&session.Event{
							Author: "worker",
							LLMResponse: model.LLMResponse{
								ErrorCode:    testAbortErrorCode,
								ErrorMessage: "stopped",
								Content: &genai.Content{
									Role: genai.RoleUser,
									Parts: []*genai.Part{
										genai.NewPartFromText("should not become artifact"),
										{FunctionResponse: &genai.FunctionResponse{
											ID:       "fc-1",
											Name:     "slow_tool",
											Response: map[string]any{"error": "stopped"},
										}},
									},
								},
							},
						}, nil)
					}
				},
			}

			cfg := adka2a.ExecutorConfig{
				Stream:         adka2a.StreamNew,
				RunnerProvider: newRunnerProvider(t, "app", r),
				AfterEventCallback: func(adka2a.ExecutorContext, *session.Event, *a2a.TaskArtifactUpdateEvent) error {
					afterEventCallbackCalls.Add(1)
					return nil
				},
				ExecuteInterceptors: []adka2a.ExecuteInterceptor{{
					AfterEvent: func(_ adka2a.InterceptorContext, ev a2a.Event, _ *session.Event) ([]a2a.Event, error) {
						afterEventCalls.Add(1)
						return []a2a.Event{ev}, nil
					},
					AfterAgent: func(_ adka2a.InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
						afterAgentCalls.Add(1)
						afterAgentState = final.Status.State
						return final, nil
					},
				}},
			}
			if useCustomConverter {
				cfg.ADKEventConverterProvider = func(context.Context, a2a.TaskInfo, adka2a.GenAIPartConverter) (adka2a.ADKEventConverter, error) {
					return func(context.Context, *session.Event) ([]a2a.Event, error) {
						converterCalls.Add(1)
						return nil, nil
					}, nil
				}
			}

			executor := adka2a.NewExecutor(cfg)
			events, err := collectSeq(executor.Execute(t.Context(), newTaskExecContext(a2a.TaskID("task-new-skip-"+name), "ctx-1")))
			if err != nil {
				t.Fatalf("Execute() error = %v, want nil", err)
			}
			if converterCalls.Load() != 0 {
				t.Errorf("converterCalls = %d, want 0", converterCalls.Load())
			}
			if afterEventCalls.Load() != 0 {
				t.Errorf("afterEventCalls = %d, want 0", afterEventCalls.Load())
			}
			if afterEventCallbackCalls.Load() != 0 {
				t.Errorf("afterEventCallbackCalls = %d, want 0", afterEventCallbackCalls.Load())
			}
			if afterAgentCalls.Load() != 1 || afterAgentState != a2a.TaskStateCanceled {
				t.Errorf("afterAgent = (%d, %s), want (1, %s)", afterAgentCalls.Load(), afterAgentState, a2a.TaskStateCanceled)
			}
			for _, ev := range events {
				if _, ok := ev.(*a2a.TaskArtifactUpdateEvent); ok {
					t.Fatalf("Execute() emitted an artifact update for INVOCATION_ABORTED, want 0")
				}
			}
			final := finalStatusUpdate(t, events)
			if final.Status.State != a2a.TaskStateCanceled {
				t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
			}
			if got := statusMessageText(final); got != "stopped" {
				t.Fatalf("final text = %q, want %q", got, "stopped")
			}
			if got := final.Metadata[adka2a.ToA2AMetaKey("error_code")]; got != testAbortErrorCode {
				t.Fatalf("final adk_error_code = %v, want %q", got, testAbortErrorCode)
			}
		})
	}
}

func TestExecutor_New_MultipleInvocationAbortedLastWinsAndDefaultMessage(t *testing.T) {
	tests := []struct {
		name     string
		messages []string
		wantText string
	}{
		{
			name:     "second_empty_uses_default",
			messages: []string{"first", ""},
			wantText: "An error occurred during processing",
		},
		{
			name:     "second_non_empty_wins",
			messages: []string{"", "second"},
			wantText: "second",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r := &plainFuncRunner{
				fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						for _, msg := range tc.messages {
							yield(&session.Event{
								Author: "worker",
								LLMResponse: model.LLMResponse{
									ErrorCode:    testAbortErrorCode,
									ErrorMessage: msg,
								},
							}, nil)
						}
					}
				},
			}

			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:         adka2a.StreamNew,
				RunnerProvider: newRunnerProvider(t, "app", r),
			})

			events, err := collectSeq(executor.Execute(t.Context(), newTaskExecContext(a2a.TaskID("task-multi-abort-"+tc.name), "ctx-1")))
			if err != nil {
				t.Fatalf("Execute() error = %v, want nil", err)
			}
			final := finalStatusUpdate(t, events)
			if final.Status.State != a2a.TaskStateCanceled {
				t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
			}
			if got := statusMessageText(final); got != tc.wantText {
				t.Fatalf("final text = %q, want %q", got, tc.wantText)
			}
		})
	}
}

func TestExecutor_New_InvocationAbortedOutranksDroppedLongRunningParts(t *testing.T) {
	dropFunctionCalls := func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
		if part.FunctionCall != nil {
			return nil, nil
		}
		return nil, nil
	}

	t.Run("invocation_aborted_event", func(t *testing.T) {
		r := &plainFuncRunner{
			fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					yield(&session.Event{
						Author:             "worker",
						LongRunningToolIDs: []string{"lr-1"},
						LLMResponse: model.LLMResponse{
							Content: &genai.Content{
								Role: genai.RoleModel,
								Parts: []*genai.Part{{
									FunctionCall: &genai.FunctionCall{ID: "lr-1", Name: "long_tool"},
								}},
							},
						},
					}, nil)
					yield(&session.Event{
						Author: "worker",
						LLMResponse: model.LLMResponse{
							ErrorCode:    testAbortErrorCode,
							ErrorMessage: "aborted after dropped long-running call",
						},
					}, nil)
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:             adka2a.StreamNew,
			RunnerProvider:     newRunnerProvider(t, "app", r),
			GenAIPartConverter: dropFunctionCalls,
		})

		events, err := collectSeq(executor.Execute(t.Context(), newTaskExecContext("task-dropped-lr-event", "ctx-1")))
		if err != nil {
			t.Fatalf("Execute() error = %v, want nil", err)
		}
		final := finalStatusUpdate(t, events)
		if final.Status.State != a2a.TaskStateCanceled {
			t.Fatalf("final state = %s, want %s (text=%q)", final.Status.State, a2a.TaskStateCanceled, statusMessageText(final))
		}
	})

	t.Run("explicit_cancel_without_abort_event", func(t *testing.T) {
		lrEmitted := make(chan struct{})
		r := &plainFuncRunner{
			fn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					yield(&session.Event{
						Author:             "worker",
						LongRunningToolIDs: []string{"lr-2"},
						LLMResponse: model.LLMResponse{
							Content: &genai.Content{
								Role: genai.RoleModel,
								Parts: []*genai.Part{{
									FunctionCall: &genai.FunctionCall{ID: "lr-2", Name: "long_tool"},
								}},
							},
						},
					}, nil)
					close(lrEmitted)
					<-ctx.Done()
					yield(nil, ctx.Err())
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:             adka2a.StreamNew,
			RunnerProvider:     newRunnerProvider(t, "app", r),
			GenAIPartConverter: dropFunctionCalls,
		})

		taskID := a2a.TaskID("task-dropped-lr-cancel")
		execDone := make(chan struct{})
		var execEvents []a2a.Event
		var execErr error
		go func() {
			defer close(execDone)
			execEvents, execErr = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
		}()

		waitSignal(t, lrEmitted, "long-running event emitted")
		_, cancelErr := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
			TaskID:    taskID,
			ContextID: "ctx-1",
		}))
		waitSignal(t, execDone, "Execute completion")

		if execErr != nil || cancelErr != nil {
			t.Fatalf("errors: exec=%v cancel=%v, want both nil", execErr, cancelErr)
		}
		final := finalStatusUpdate(t, execEvents)
		if final.Status.State != a2a.TaskStateCanceled {
			t.Fatalf("final state = %s, want %s (text=%q)", final.Status.State, a2a.TaskStateCanceled, statusMessageText(final))
		}
	})
}

func TestExecutor_New_AbortedWithoutEventOutranksFailureAndInputRequired(t *testing.T) {
	tests := []struct {
		name  string
		event *session.Event
	}{
		{
			name: "outranks_unresolved_failure",
			event: &session.Event{
				Author: "worker",
				LLMResponse: model.LLMResponse{
					ErrorCode:    "ERROR",
					ErrorMessage: "failed earlier",
				},
			},
		},
		{
			name: "outranks_input_required",
			event: &session.Event{
				Author:             "worker",
				LongRunningToolIDs: []string{"lr-1"},
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Role: genai.RoleModel,
						Parts: []*genai.Part{{
							FunctionCall: &genai.FunctionCall{ID: "lr-1", Name: "long_tool"},
						}},
					},
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			eventEmitted := make(chan struct{})
			r := &plainFuncRunner{
				fn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						yield(tc.event, nil)
						close(eventEmitted)
						<-ctx.Done()
						yield(nil, ctx.Err())
					}
				},
			}

			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:         adka2a.StreamNew,
				RunnerProvider: newRunnerProvider(t, "app", r),
			})

			taskID := a2a.TaskID("task-new-abort-outranks-" + tc.name)
			execDone := make(chan struct{})
			var execEvents []a2a.Event
			var execErr error
			go func() {
				defer close(execDone)
				execEvents, execErr = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
			}()

			waitSignal(t, eventEmitted, "first event emitted")
			cancelEvents, cancelErr := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
				TaskID:    taskID,
				ContextID: "ctx-1",
			}))
			waitSignal(t, execDone, "Execute completion")

			if execErr != nil || cancelErr != nil {
				t.Fatalf("errors: exec=%v cancel=%v, want nil", execErr, cancelErr)
			}
			if len(cancelEvents) != 0 {
				t.Fatalf("Cancel() yielded %d events, want 0", len(cancelEvents))
			}
			final := finalStatusUpdate(t, execEvents)
			if final.Status.State != a2a.TaskStateCanceled {
				t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
			}
			if final.Status.Message != nil {
				t.Fatalf("final message = %v, want nil", final.Status.Message)
			}
			if got := final.Metadata[adka2a.ToA2AMetaKey("app_name")]; got != "app" {
				t.Fatalf("final adk_app_name = %v, want %q", got, "app")
			}
		})
	}
}

func TestExecutor_Cancel_ConcurrentAndPanicUnblocksWaiter(t *testing.T) {
	t.Run("eight_concurrent_cancels_on_one_task", func(t *testing.T) {
		runStarted := make(chan struct{})
		r := &plainFuncRunner{
			fn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					close(runStarted)
					<-ctx.Done()
					yield(nil, ctx.Err())
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamNew,
			RunnerProvider: newRunnerProvider(t, "app", r),
		})

		taskID := a2a.TaskID("task-8-cancels")
		execDone := make(chan struct{})
		var execEvents []a2a.Event
		var execErr error
		go func() {
			defer close(execDone)
			execEvents, execErr = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
		}()

		waitSignal(t, runStarted, "runner start")

		var wg sync.WaitGroup
		errCh := make(chan error, 8)
		for range 8 {
			wg.Go(func() {
				_, err := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
					TaskID:    taskID,
					ContextID: "ctx-1",
				}))
				errCh <- err
			})
		}

		doneAll := make(chan struct{})
		go func() {
			wg.Wait()
			close(doneAll)
		}()
		waitSignal(t, doneAll, "8 concurrent cancels")
		waitSignal(t, execDone, "Execute completion")
		close(errCh)

		if execErr != nil {
			t.Fatalf("Execute() error = %v, want nil", execErr)
		}
		if got := finalStatusUpdate(t, execEvents).Status.State; got != a2a.TaskStateCanceled {
			t.Fatalf("Execute() final state = %s, want %s", got, a2a.TaskStateCanceled)
		}
		for err := range errCh {
			if err != nil {
				t.Fatalf("concurrent Cancel() error = %v, want nil", err)
			}
		}
	})

	t.Run("ten_distinct_tasks_concurrent_execute_and_cancel", func(t *testing.T) {
		const numTasks = 10
		started := make([]chan struct{}, numTasks)
		for i := range started {
			started[i] = make(chan struct{})
		}

		r := &plainFuncRunner{
			fn: func(ctx context.Context, _, sessionID string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					var idx int
					if _, err := fmt.Sscanf(sessionID, "ctx-%d", &idx); err == nil && idx >= 0 && idx < numTasks {
						close(started[idx])
						if idx%2 == 0 {
							<-ctx.Done()
							yield(nil, ctx.Err())
							return
						}
					}
					yield(&session.Event{
						Author: "worker",
						LLMResponse: model.LLMResponse{
							Content: genai.NewContentFromText("ok", genai.RoleModel),
						},
					}, nil)
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamNew,
			RunnerProvider: newRunnerProvider(t, "app", r),
		})

		var wg sync.WaitGroup
		states := make([]a2a.TaskState, numTasks)
		errs := make([]error, numTasks)

		for i := range numTasks {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				taskID := a2a.TaskID(fmt.Sprintf("task-multi-%d", idx))
				ctxID := fmt.Sprintf("ctx-%d", idx)
				events, err := collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, ctxID)))
				errs[idx] = err
				if len(events) > 0 {
					for _, ev := range slices.Backward(events) {
						if u, ok := ev.(*a2a.TaskStatusUpdateEvent); ok {
							states[idx] = u.Status.State
							break
						}
					}
				}
			}(i)
		}

		for i := 0; i < numTasks; i += 2 {
			waitSignal(t, started[i], fmt.Sprintf("task %d start", i))
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				taskID := a2a.TaskID(fmt.Sprintf("task-multi-%d", idx))
				ctxID := fmt.Sprintf("ctx-%d", idx)
				_, err := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
					TaskID:    taskID,
					ContextID: ctxID,
				}))
				if err != nil {
					t.Errorf("Cancel(%s) error = %v", taskID, err)
				}
			}(i)
		}

		allDone := make(chan struct{})
		go func() {
			wg.Wait()
			close(allDone)
		}()
		waitSignal(t, allDone, "10 concurrent tasks")

		for i := range numTasks {
			if errs[i] != nil {
				t.Errorf("task %d error = %v, want nil", i, errs[i])
			}
			want := a2a.TaskStateCompleted
			if i%2 == 0 {
				want = a2a.TaskStateCanceled
			}
			if states[i] != want {
				t.Errorf("task %d final state = %s, want %s", i, states[i], want)
			}
		}
	})

	t.Run("runner_panic_unblocks_waiting_cancel", func(t *testing.T) {
		runStarted := make(chan struct{})
		r := &plainFuncRunner{
			fn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(func(*session.Event, error) bool) {
					close(runStarted)
					<-ctx.Done()
					panic("runner boom")
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamNew,
			RunnerProvider: newRunnerProvider(t, "app", r),
		})

		taskID := a2a.TaskID("task-panic")
		panicked := make(chan any, 1)
		go func() {
			defer func() {
				panicked <- recover()
			}()
			_, _ = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-panic")))
		}()

		waitSignal(t, runStarted, "panicking runner start")

		cancelDone := make(chan struct{})
		var cancelEvents []a2a.Event
		var cancelErr error
		go func() {
			defer close(cancelDone)
			cancelEvents, cancelErr = collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
				TaskID:    taskID,
				ContextID: "ctx-panic",
			}))
		}()

		waitSignal(t, cancelDone, "Cancel unblock after panic")
		select {
		case rcv := <-panicked:
			if rcv != "runner boom" {
				t.Fatalf("recovered panic = %v, want %q", rcv, "runner boom")
			}
		case <-time.After(5 * time.Second):
			t.Fatal("timed out waiting for runner panic")
		}
		if cancelErr != nil {
			t.Fatalf("Cancel() error = %v, want nil", cancelErr)
		}
		if len(cancelEvents) != 1 || finalStatusUpdate(t, cancelEvents).Status.State != a2a.TaskStateCanceled {
			t.Fatalf("Cancel() events = %v, want 1 TaskStateCanceled", cancelEvents)
		}
	})
}

func TestExecutor_Legacy_FailedBeforeInvocationAbortedEndsCanceled(t *testing.T) {
	t.Run("legacy_error_then_invocation_aborted", func(t *testing.T) {
		r := &plainFuncRunner{
			fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					yield(&session.Event{
						Author: "worker",
						LLMResponse: model.LLMResponse{
							ErrorCode:    "ERROR",
							ErrorMessage: "boom",
						},
					}, nil)
					yield(&session.Event{
						Author: "worker",
						LLMResponse: model.LLMResponse{
							ErrorCode:    testAbortErrorCode,
							ErrorMessage: "aborted",
						},
					}, nil)
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamLegacy,
			RunnerProvider: newRunnerProvider(t, "app", r),
		})

		events, err := collectSeq(executor.Execute(t.Context(), newTaskExecContext("task-err-then-abort-legacy", "ctx-1")))
		if err != nil {
			t.Fatalf("Execute() error = %v, want nil", err)
		}
		final := finalStatusUpdate(t, events)
		if final.Status.State != a2a.TaskStateCanceled {
			t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
		}
		if got := statusMessageText(final); got != "aborted" {
			t.Fatalf("final text = %q, want %q", got, "aborted")
		}
	})

	t.Run("legacy_custom_converter_failed_then_canceled", func(t *testing.T) {
		r := &plainFuncRunner{
			fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					yield(&session.Event{Author: "worker"}, nil)
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamLegacy,
			RunnerProvider: newRunnerProvider(t, "app", r),
			LegacyEventConverter: func(ctx adka2a.InterceptorContext, _ *session.Event, _ adka2a.GenAIPartConverter) ([]a2a.Event, error) {
				req := ctx.RequestContext()
				return []a2a.Event{
					a2a.NewStatusUpdateEvent(req, a2a.TaskStateFailed, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("boom"))),
					a2a.NewStatusUpdateEvent(req, a2a.TaskStateCanceled, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("canceled"))),
				}, nil
			},
		})

		events, err := collectSeq(executor.Execute(t.Context(), newTaskExecContext("task-custom-fail-then-cancel", "ctx-1")))
		if err != nil {
			t.Fatalf("Execute() error = %v, want nil", err)
		}
		final := finalStatusUpdate(t, events)
		if final.Status.State != a2a.TaskStateCanceled {
			t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
		}
		if got := statusMessageText(final); got != "canceled" {
			t.Fatalf("final text = %q, want %q", got, "canceled")
		}
	})

	t.Run("legacy_error_then_cancel_without_abort_event", func(t *testing.T) {
		errEmitted := make(chan struct{})
		r := &plainFuncRunner{
			fn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					yield(&session.Event{
						Author: "worker",
						LLMResponse: model.LLMResponse{
							ErrorCode:    "ERROR",
							ErrorMessage: "boom",
						},
					}, nil)
					close(errEmitted)
					<-ctx.Done()
					yield(nil, ctx.Err())
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamLegacy,
			RunnerProvider: newRunnerProvider(t, "app", r),
		})

		taskID := a2a.TaskID("task-err-then-cancel-legacy")
		execDone := make(chan struct{})
		var execEvents []a2a.Event
		var execErr error
		go func() {
			defer close(execDone)
			execEvents, execErr = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
		}()

		waitSignal(t, errEmitted, "error event emitted")
		_, cancelErr := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
			TaskID:    taskID,
			ContextID: "ctx-1",
		}))
		waitSignal(t, execDone, "Execute completion")

		if execErr != nil || cancelErr != nil {
			t.Fatalf("errors: exec=%v cancel=%v, want nil", execErr, cancelErr)
		}
		final := finalStatusUpdate(t, execEvents)
		if final.Status.State != a2a.TaskStateCanceled {
			t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
		}
		if final.Status.Message != nil {
			t.Fatalf("final message = %v, want nil", final.Status.Message)
		}
	})

	t.Run("new_error_then_invocation_aborted", func(t *testing.T) {
		r := &plainFuncRunner{
			fn: func(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					yield(&session.Event{
						Author: "worker",
						LLMResponse: model.LLMResponse{
							ErrorCode:    "ERROR",
							ErrorMessage: "boom",
						},
					}, nil)
					yield(&session.Event{
						Author: "worker",
						LLMResponse: model.LLMResponse{
							ErrorCode:    testAbortErrorCode,
							ErrorMessage: "aborted",
						},
					}, nil)
				}
			},
		}

		executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamNew,
			RunnerProvider: newRunnerProvider(t, "app", r),
		})

		events, err := collectSeq(executor.Execute(t.Context(), newTaskExecContext("task-err-then-abort-new", "ctx-1")))
		if err != nil {
			t.Fatalf("Execute() error = %v, want nil", err)
		}
		final := finalStatusUpdate(t, events)
		if final.Status.State != a2a.TaskStateCanceled {
			t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateCanceled)
		}
		if got := statusMessageText(final); got != "aborted" {
			t.Fatalf("final text = %q, want %q", got, "aborted")
		}
	})
}

func TestExecutor_Execute_DuplicateActiveTaskIDReturnsErrTaskAlreadyRunning(t *testing.T) {
	for _, sc := range bothStreams {
		t.Run(sc.name, func(t *testing.T) {
			runStarted := make(chan struct{})
			var startOnce sync.Once
			r := &plainFuncRunner{
				fn: func(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
					return func(yield func(*session.Event, error) bool) {
						startOnce.Do(func() { close(runStarted) })
						<-ctx.Done()
						yield(nil, ctx.Err())
					}
				},
			}

			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				Stream:         sc.mode,
				RunnerProvider: newRunnerProvider(t, "app", r),
			})

			taskID := a2a.TaskID("task-dup-" + sc.name)
			firstDone := make(chan struct{})
			var firstEvents []a2a.Event
			var firstErr error
			go func() {
				defer close(firstDone)
				firstEvents, firstErr = collectSeq(executor.Execute(t.Context(), newTaskExecContext(taskID, "ctx-1")))
			}()

			waitSignal(t, runStarted, "first runner start")

			dupCtx, cancelDup := context.WithTimeout(t.Context(), 500*time.Millisecond)
			defer cancelDup()
			dupEvents, dupErr := collectSeq(executor.Execute(dupCtx, newTaskExecContext(taskID, "ctx-1")))
			if !errors.Is(dupErr, adka2a.ErrTaskAlreadyRunning) {
				t.Fatalf("duplicate Execute() error = %v, want %v", dupErr, adka2a.ErrTaskAlreadyRunning)
			}
			if len(dupEvents) != 0 {
				t.Fatalf("duplicate Execute() yielded %d events, want 0", len(dupEvents))
			}

			// First execution must remain active and cancelable.
			cancelEvents, cancelErr := collectSeq(executor.Cancel(t.Context(), &a2asrv.ExecutorContext{
				TaskID:    taskID,
				ContextID: "ctx-1",
			}))
			waitSignal(t, firstDone, "first Execute completion")

			if firstErr != nil || cancelErr != nil {
				t.Fatalf("errors: first=%v cancel=%v, want nil", firstErr, cancelErr)
			}
			if len(cancelEvents) != 0 {
				t.Fatalf("Cancel() yielded %d events, want 0", len(cancelEvents))
			}
			if got := finalStatusUpdate(t, firstEvents).Status.State; got != a2a.TaskStateCanceled {
				t.Fatalf("first Execute() final state = %s, want %s", got, a2a.TaskStateCanceled)
			}
		})
	}
}
