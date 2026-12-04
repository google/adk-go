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
	"sync"
	"sync/atomic"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/log"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/server/adka2a/internal/cancelqueue"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// activeTaskRun tracks one in-flight execution so Cancel can signal abort,
// wait for teardown, and suppress duplicate terminal canceled status updates
// on the same target queue. Nil-receiver methods are no-ops.
type activeTaskRun struct {
	taskID                a2a.TaskID
	queue                 any
	hasQueue              bool
	abortOnce             sync.Once
	abortCh               chan struct{}
	doneOnce              sync.Once
	done                  chan struct{}
	terminalCancelEmitted atomic.Bool
}

func (r *activeTaskRun) triggerAbort() {
	if r == nil {
		return
	}
	r.abortOnce.Do(func() {
		close(r.abortCh)
	})
}

func (r *activeTaskRun) isAborted() bool {
	if r == nil {
		return false
	}
	select {
	case <-r.abortCh:
		return true
	default:
		return false
	}
}

func (r *activeTaskRun) abortSignal() <-chan struct{} {
	if r == nil {
		return nil
	}
	return r.abortCh
}

func (r *activeTaskRun) finish() {
	if r == nil {
		return
	}
	r.doneOnce.Do(func() {
		close(r.done)
	})
}

func (r *activeTaskRun) markTerminalCancelEmitted() {
	if r == nil {
		return
	}
	r.terminalCancelEmitted.Store(true)
}

func (r *activeTaskRun) matchesCancelQueue(cancelQueue any, hasCancelQueue bool) bool {
	if r == nil {
		return false
	}
	if !r.hasQueue && !hasCancelQueue {
		return true
	}
	if !r.hasQueue || !hasCancelQueue {
		return false
	}
	return cancelqueue.Same(r.queue, cancelQueue)
}

// activeTaskRegistry maps active task IDs to their in-flight runs. Its zero
// value is ready for concurrent use.
type activeTaskRegistry struct {
	mu   sync.Mutex
	runs map[a2a.TaskID]*activeTaskRun
}

func (reg *activeTaskRegistry) start(taskID a2a.TaskID, queue any, hasQueue bool) (*activeTaskRun, error) {
	reg.mu.Lock()
	defer reg.mu.Unlock()
	if reg.runs == nil {
		reg.runs = make(map[a2a.TaskID]*activeTaskRun)
	}
	if _, exists := reg.runs[taskID]; exists {
		return nil, fmt.Errorf("%w: %s", ErrTaskAlreadyRunning, taskID)
	}
	run := &activeTaskRun{
		taskID:   taskID,
		queue:    queue,
		hasQueue: hasQueue,
		abortCh:  make(chan struct{}),
		done:     make(chan struct{}),
	}
	reg.runs[taskID] = run
	return run, nil
}

func (reg *activeTaskRegistry) get(taskID a2a.TaskID) *activeTaskRun {
	reg.mu.Lock()
	defer reg.mu.Unlock()
	return reg.runs[taskID]
}

func (reg *activeTaskRegistry) finish(run *activeTaskRun) {
	if run == nil {
		return
	}
	reg.mu.Lock()
	if reg.runs[run.taskID] == run {
		delete(reg.runs, run.taskID)
	}
	reg.mu.Unlock()
	run.finish()
}

// consumeRunnerWithAbort drives r for one execution while propagating both
// activeRun's abort signal and external cancellation of ctx.
//
// When r implements [AbortableRunner], RunWithAbort receives a context
// decoupled from ctx cancellation via [context.WithoutCancel] alongside
// activeRun's abort channel so the runner can finish sealing and persisting
// the session on abort or external cancellation. Plain [Runner]
// implementations receive a child context canceled when activeRun aborts.
//
// onEvent returns false when the caller stopped consuming or already handled a
// processing failure; consumeRunnerWithAbort then stops ranging and reports
// stopped=true without yielding further errors.
func consumeRunnerWithAbort(
	ctx context.Context,
	r Runner,
	userID, sessionID string,
	msg *genai.Content,
	runConfig agent.RunConfig,
	activeRun *activeTaskRun,
	onEvent func(*session.Event) bool,
) (runErr error, stopped bool) {
	if err := ctx.Err(); err != nil {
		activeRun.triggerAbort()
		return err, false
	}
	if activeRun.isAborted() {
		return nil, false
	}

	var seq iter.Seq2[*session.Event, error]
	if ar, ok := r.(AbortableRunner); ok {
		stopExternal := context.AfterFunc(ctx, activeRun.triggerAbort)
		defer stopExternal()
		seq = ar.RunWithAbort(context.WithoutCancel(ctx), userID, sessionID, msg, runConfig, activeRun.abortSignal())
	} else {
		runCtx, cancelRun := context.WithCancel(ctx)
		defer cancelRun()
		stopWatch := make(chan struct{})
		var watchWG sync.WaitGroup
		watchWG.Go(func() {
			select {
			case <-activeRun.abortSignal():
				cancelRun()
			case <-stopWatch:
			}
		})
		defer func() {
			close(stopWatch)
			watchWG.Wait()
		}()
		seq = r.Run(runCtx, userID, sessionID, msg, runConfig)
	}

	for adkEvent, adkErr := range seq {
		if err := ctx.Err(); err != nil {
			// Trigger abort synchronously before exiting the iterator so a
			// deferred runner seal hook always observes the aborted state.
			activeRun.triggerAbort()
			return err, false
		}
		if adkErr != nil {
			// A compaction failure is bookkeeping, not the task. The agent has
			// already answered and its events are persisted, so failing the
			// task would report work as lost that the caller has in hand.
			if errors.Is(adkErr, compaction.ErrCompaction) {
				log.Warn(ctx, "context compaction failed", "error", adkErr)
				continue
			}
			if activeRun.isAborted() && errors.Is(adkErr, context.Canceled) {
				return nil, false
			}
			return adkErr, false
		}
		if !onEvent(adkEvent) {
			return nil, true
		}
	}
	if err := ctx.Err(); err != nil {
		activeRun.triggerAbort()
		return err, false
	}
	return nil, false
}
