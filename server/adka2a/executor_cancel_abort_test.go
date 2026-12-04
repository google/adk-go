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
	"iter"
	"sync"
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/a2a"
	"github.com/a2aproject/a2a-go/a2asrv"
	"github.com/a2aproject/a2a-go/a2asrv/eventqueue"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/server/adka2a"
	"google.golang.org/adk/v2/session"
)

type blockingCompatRunner struct {
	started chan struct{}
	once    sync.Once
}

func (r *blockingCompatRunner) Run(ctx context.Context, _, _ string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		r.once.Do(func() { close(r.started) })
		<-ctx.Done()
		yield(nil, ctx.Err())
	}
}

func newCompatProvider(t *testing.T, r adka2a.Runner) adka2a.RunnerProvider {
	t.Helper()
	a, err := agent.New(agent.Config{
		Name: "worker",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	cfg := adka2a.RunnerConfig{
		AppName:        "app",
		Agent:          a,
		SessionService: session.InMemoryService(),
	}
	return func(context.Context, *a2asrv.RequestContext, *plugin.Plugin) (adka2a.RunnerConfig, adka2a.Runner, error) {
		return cfg, r, nil
	}
}

func newCompatReqCtx(taskID a2a.TaskID, contextID string) *a2asrv.RequestContext {
	return &a2asrv.RequestContext{
		TaskID:    taskID,
		ContextID: contextID,
		Message:   a2a.NewMessage(a2a.MessageRoleUser, a2a.TextPart{Text: "hello"}),
	}
}

type syncRecordingQueue struct {
	mu     sync.Mutex
	events []a2a.Event
	failFn func(a2a.Event) error
	failed bool
}

func (q *syncRecordingQueue) Read(context.Context) (a2a.Event, a2a.TaskVersion, error) {
	return nil, 0, errors.New("write-only")
}

func (q *syncRecordingQueue) Write(_ context.Context, ev a2a.Event) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.failFn != nil && !q.failed {
		if err := q.failFn(ev); err != nil {
			q.failed = true
			return err
		}
	}
	q.events = append(q.events, ev)
	return nil
}

func (q *syncRecordingQueue) WriteVersioned(ctx context.Context, ev a2a.Event, _ a2a.TaskVersion) error {
	return q.Write(ctx, ev)
}

func (q *syncRecordingQueue) Close() error { return nil }

func (q *syncRecordingQueue) snapshot() []a2a.Event {
	q.mu.Lock()
	defer q.mu.Unlock()
	out := make([]a2a.Event, len(q.events))
	copy(out, q.events)
	return out
}

// nonComparableValueQueue is a non-comparable struct value (contains a slice
// field) implementing eventqueue.Queue to verify queue comparison never panics.
type nonComparableValueQueue struct {
	sink *syncRecordingQueue
	tag  []int
}

func (q nonComparableValueQueue) Read(ctx context.Context) (a2a.Event, a2a.TaskVersion, error) {
	return q.sink.Read(ctx)
}

func (q nonComparableValueQueue) Write(ctx context.Context, ev a2a.Event) error {
	return q.sink.Write(ctx, ev)
}

func (q nonComparableValueQueue) WriteVersioned(ctx context.Context, ev a2a.Event, v a2a.TaskVersion) error {
	return q.sink.WriteVersioned(ctx, ev, v)
}

func (q nonComparableValueQueue) Close() error { return q.sink.Close() }

func waitCompatSignal(t *testing.T, ch <-chan struct{}, label string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for %s", label)
	}
}

func waitCompatErr(t *testing.T, ch <-chan error, label string) error {
	t.Helper()
	select {
	case err := <-ch:
		return err
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for %s", label)
		return nil
	}
}

func canceledUpdates(events []a2a.Event) []*a2a.TaskStatusUpdateEvent {
	var out []*a2a.TaskStatusUpdateEvent
	for _, ev := range events {
		if u, ok := ev.(*a2a.TaskStatusUpdateEvent); ok && u.Status.State == a2a.TaskStateCanceled {
			out = append(out, u)
		}
	}
	return out
}

func TestCompatExecutor_Cancel_QueueSemanticsAndWriteError(t *testing.T) {
	t.Run("separate_queues_metadata_and_bare_canceled", func(t *testing.T) {
		for _, mode := range []adka2a.StreamMode{adka2a.StreamLegacy, adka2a.StreamNew} {
			name := "legacy"
			if mode == adka2a.StreamNew {
				name = "new"
			}
			t.Run(name, func(t *testing.T) {
				r := &blockingCompatRunner{started: make(chan struct{})}
				exec := adka2a.NewExecutor(adka2a.ExecutorConfig{
					Stream:         mode,
					RunnerProvider: newCompatProvider(t, r),
				})

				execQueue := &syncRecordingQueue{}
				cancelQueue := &syncRecordingQueue{}
				taskID := a2a.TaskID("compat-sep-" + name)

				execDone := make(chan error, 1)
				go func() {
					execDone <- exec.Execute(t.Context(), newCompatReqCtx(taskID, "ctx-1"), execQueue)
				}()

				waitCompatSignal(t, r.started, "runner start")

				if err := exec.Cancel(t.Context(), &a2asrv.RequestContext{TaskID: taskID, ContextID: "ctx-1"}, cancelQueue); err != nil {
					t.Fatalf("Cancel() error = %v, want nil", err)
				}
				if err := waitCompatErr(t, execDone, "Execute completion"); err != nil {
					t.Fatalf("Execute() error = %v, want nil", err)
				}

				execCanceled := canceledUpdates(execQueue.snapshot())
				if len(execCanceled) != 1 {
					t.Fatalf("execQueue canceled updates = %d, want 1", len(execCanceled))
				}
				if !execCanceled[0].Final {
					t.Error("execQueue canceled update Final = false, want true")
				}
				if got := execCanceled[0].Metadata["adk_app_name"]; got != "app" {
					t.Errorf("execQueue canceled adk_app_name = %v, want %q", got, "app")
				}

				cancelCanceled := canceledUpdates(cancelQueue.snapshot())
				if len(cancelCanceled) != 1 {
					t.Fatalf("cancelQueue canceled updates = %d, want 1", len(cancelCanceled))
				}
				if !cancelCanceled[0].Final {
					t.Error("cancelQueue canceled update Final = false, want true")
				}
				if cancelCanceled[0].Status.Message != nil {
					t.Errorf("cancelQueue canceled message = %v, want nil", cancelCanceled[0].Status.Message)
				}
				if cancelCanceled[0].Metadata != nil {
					t.Errorf("cancelQueue canceled metadata = %v, want nil", cancelCanceled[0].Metadata)
				}
			})
		}
	})

	t.Run("non_comparable_queue_values_do_not_panic", func(t *testing.T) {
		r := &blockingCompatRunner{started: make(chan struct{})}
		exec := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamNew,
			RunnerProvider: newCompatProvider(t, r),
		})

		execSink := &syncRecordingQueue{}
		cancelSink := &syncRecordingQueue{}
		var execQueue eventqueue.Queue = nonComparableValueQueue{sink: execSink, tag: []int{1}}
		var cancelQueue eventqueue.Queue = nonComparableValueQueue{sink: cancelSink, tag: []int{1}}

		taskID := a2a.TaskID("compat-noncomp")
		execDone := make(chan error, 1)
		go func() {
			execDone <- exec.Execute(t.Context(), newCompatReqCtx(taskID, "ctx-1"), execQueue)
		}()

		waitCompatSignal(t, r.started, "runner start")

		if err := exec.Cancel(t.Context(), &a2asrv.RequestContext{TaskID: taskID, ContextID: "ctx-1"}, cancelQueue); err != nil {
			t.Fatalf("Cancel() error = %v, want nil", err)
		}
		if err := waitCompatErr(t, execDone, "Execute completion"); err != nil {
			t.Fatalf("Execute() error = %v, want nil", err)
		}
		if len(canceledUpdates(execSink.snapshot())) != 1 {
			t.Fatalf("execSink canceled updates = %d, want 1", len(canceledUpdates(execSink.snapshot())))
		}
		if len(canceledUpdates(cancelSink.snapshot())) != 1 {
			t.Fatalf("cancelSink canceled updates = %d, want 1", len(canceledUpdates(cancelSink.snapshot())))
		}
	})

	t.Run("write_error_on_final_canceled_retries_in_cancel", func(t *testing.T) {
		writeErr := errors.New("queue write failed")
		r := &blockingCompatRunner{started: make(chan struct{})}
		exec := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamNew,
			RunnerProvider: newCompatProvider(t, r),
		})

		sharedQueue := &syncRecordingQueue{
			failFn: func(ev a2a.Event) error {
				if u, ok := ev.(*a2a.TaskStatusUpdateEvent); ok && u.Status.State == a2a.TaskStateCanceled {
					return writeErr
				}
				return nil
			},
		}

		taskID := a2a.TaskID("compat-write-err")
		execDone := make(chan error, 1)
		go func() {
			execDone <- exec.Execute(t.Context(), newCompatReqCtx(taskID, "ctx-1"), sharedQueue)
		}()

		waitCompatSignal(t, r.started, "runner start")

		if err := exec.Cancel(t.Context(), &a2asrv.RequestContext{TaskID: taskID, ContextID: "ctx-1"}, sharedQueue); err != nil {
			t.Fatalf("Cancel() error = %v, want nil", err)
		}
		if err := waitCompatErr(t, execDone, "Execute completion"); !errors.Is(err, writeErr) {
			t.Fatalf("Execute() error = %v, want %v", err, writeErr)
		}
		if got := len(canceledUpdates(sharedQueue.snapshot())); got != 1 {
			t.Fatalf("sharedQueue canceled updates = %d, want 1 (retried by Cancel)", got)
		}
	})

	t.Run("before_execute_callback_returning_background_ctx_preserves_queue_dedup", func(t *testing.T) {
		for _, mode := range []adka2a.StreamMode{adka2a.StreamLegacy, adka2a.StreamNew} {
			name := "legacy"
			if mode == adka2a.StreamNew {
				name = "new"
			}
			t.Run(name, func(t *testing.T) {
				r := &blockingCompatRunner{started: make(chan struct{})}
				exec := adka2a.NewExecutor(adka2a.ExecutorConfig{
					Stream:         mode,
					RunnerProvider: newCompatProvider(t, r),
					BeforeExecuteCallback: func(_ context.Context, _ *a2asrv.RequestContext) (context.Context, error) {
						return context.Background(), nil
					},
				})

				sharedQueue := &syncRecordingQueue{}
				taskID := a2a.TaskID("compat-bg-ctx-" + name)
				execDone := make(chan error, 1)
				go func() {
					execDone <- exec.Execute(t.Context(), newCompatReqCtx(taskID, "ctx-1"), sharedQueue)
				}()

				waitCompatSignal(t, r.started, "runner start")

				if err := exec.Cancel(t.Context(), &a2asrv.RequestContext{TaskID: taskID, ContextID: "ctx-1"}, sharedQueue); err != nil {
					t.Fatalf("Cancel() error = %v, want nil", err)
				}
				if err := waitCompatErr(t, execDone, "Execute completion"); err != nil {
					t.Fatalf("Execute() error = %v, want nil", err)
				}
				if got := len(canceledUpdates(sharedQueue.snapshot())); got != 1 {
					t.Fatalf("sharedQueue canceled updates = %d, want 1 (duplicate suppressed)", got)
				}
			})
		}
	})

	t.Run("reexported_err_task_already_running_and_abortable_runner", func(t *testing.T) {
		r := &blockingCompatRunner{started: make(chan struct{})}
		exec := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamNew,
			RunnerProvider: newCompatProvider(t, r),
		})

		sharedQueue := &syncRecordingQueue{}
		taskID := a2a.TaskID("compat-dup-task")
		execDone := make(chan error, 1)
		go func() {
			execDone <- exec.Execute(t.Context(), newCompatReqCtx(taskID, "ctx-1"), sharedQueue)
		}()

		waitCompatSignal(t, r.started, "runner start")

		dupCtx, cancelDup := context.WithTimeout(t.Context(), 500*time.Millisecond)
		defer cancelDup()
		dupQueue := &syncRecordingQueue{}
		dupErr := exec.Execute(dupCtx, newCompatReqCtx(taskID, "ctx-1"), dupQueue)
		if !errors.Is(dupErr, adka2a.ErrTaskAlreadyRunning) {
			t.Fatalf("duplicate Execute() error = %v, want %v", dupErr, adka2a.ErrTaskAlreadyRunning)
		}
		if len(dupQueue.snapshot()) != 0 {
			t.Fatalf("duplicate Execute() wrote %d events, want 0", len(dupQueue.snapshot()))
		}

		if err := exec.Cancel(t.Context(), &a2asrv.RequestContext{TaskID: taskID, ContextID: "ctx-1"}, sharedQueue); err != nil {
			t.Fatalf("Cancel() error = %v, want nil", err)
		}
		if err := waitCompatErr(t, execDone, "Execute completion"); err != nil {
			t.Fatalf("Execute() error = %v, want nil", err)
		}
		var _ adka2a.AbortableRunner = (*compatAbortableCheck)(nil)
	})

	t.Run("decorator_value_queue_wrapping_non_comparable_queue_does_not_panic", func(t *testing.T) {
		r := &blockingCompatRunner{started: make(chan struct{})}
		exec := adka2a.NewExecutor(adka2a.ExecutorConfig{
			Stream:         adka2a.StreamNew,
			RunnerProvider: newCompatProvider(t, r),
		})

		backing := &syncRecordingQueue{}
		nonCompVal := funcBackedCompatQueue{
			writeFn: backing.Write,
		}
		decQueue := decoratorValueCompatQueue{Queue: nonCompVal}

		taskID := a2a.TaskID("compat-decorator-noncomp")
		execDone := make(chan error, 1)
		go func() {
			execDone <- exec.Execute(t.Context(), newCompatReqCtx(taskID, "ctx-1"), decQueue)
		}()

		waitCompatSignal(t, r.started, "runner start")

		if err := exec.Cancel(t.Context(), &a2asrv.RequestContext{TaskID: taskID, ContextID: "ctx-1"}, decQueue); err != nil {
			t.Fatalf("Cancel() error = %v, want nil", err)
		}
		if err := waitCompatErr(t, execDone, "Execute completion"); err != nil {
			t.Fatalf("Execute() error = %v, want nil", err)
		}
		if got := len(canceledUpdates(backing.snapshot())); got != 2 {
			t.Fatalf("non-comparable value queue canceled updates = %d, want 2 (no panic, treated as distinct)", got)
		}
	})
}

type decoratorValueCompatQueue struct {
	eventqueue.Queue
}

type funcBackedCompatQueue struct {
	writeFn func(context.Context, a2a.Event) error
}

func (q funcBackedCompatQueue) Read(context.Context) (a2a.Event, a2a.TaskVersion, error) {
	return nil, 0, errors.New("not implemented")
}

func (q funcBackedCompatQueue) Write(ctx context.Context, ev a2a.Event) error {
	return q.writeFn(ctx, ev)
}

func (q funcBackedCompatQueue) WriteVersioned(ctx context.Context, ev a2a.Event, _ a2a.TaskVersion) error {
	return q.writeFn(ctx, ev)
}

func (funcBackedCompatQueue) Close() error { return nil }

type compatAbortableCheck struct{}

func (*compatAbortableCheck) RunWithAbort(context.Context, string, string, *genai.Content, agent.RunConfig, <-chan struct{}) iter.Seq2[*session.Event, error] {
	return nil
}
