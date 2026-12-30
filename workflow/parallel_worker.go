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

package workflow

import (
	"fmt"
	"iter"
	"reflect"
	"runtime/debug"
	"strconv"
	"sync"
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

// ParallelWorker runs a wrapped node in parallel for each item in the input list.
type ParallelWorker struct {
	BaseNode
	wrapped        Node
	maxConcurrency int
	retryCfg       *RetryConfig
}

// NewParallelWorker creates a new ParallelWorker node.
// maxConcurrency <= 0 means no limit on concurrency.
func NewParallelWorker(name string, wrapped Node, maxConcurrency int, cfg NodeConfig) (*ParallelWorker, error) {
	if wrapped.Config().RetryConfig != nil {
		return nil, fmt.Errorf("ParallelWorker %s: wrapped node %s cannot have RetryConfig", name, wrapped.Name())
	}
	retryCfg := cfg.RetryConfig
	cfg.RetryConfig = nil // Hide from scheduler, so it does not try to retry the node itself.

	return &ParallelWorker{
		BaseNode:       BaseNode{name: name, config: cfg},
		wrapped:        wrapped,
		maxConcurrency: maxConcurrency,
		retryCfg:       retryCfg,
	}, nil
}

// Run executes the wrapped node in parallel for each item in the input list.
// It aggregates the "output" from each wrapped node execution into a list and
// yields a single final event with the aggregated list as output.
//
// RetryConfig in the wrapped nodes are not allowed, only the parent node (ParallelWorker)
// will be respected. Each failed input will be retried based on the RetryConfig independently from other inputs.
// Which means for the input: []any{"a", "b", "c"}, if "b" always fails, and MaxAttempt is 3
// the ParallelWorker will perform 1 ("a") + 3 ("b" retried) + 1 ("c") = 5 calls in total.
//
// If any of the wrapped node executions returns a non-retryable error, the workflow
// will fail fast, cancel other in-flight workers, and return this first encountered error.
// When several items fail at about the same time, which of their errors is
// returned is not specified. A panic in the wrapped node is recovered and
// handled as an error for the item it was running on.
//
// If ctx is done by the time the workers finish and no item has failed, Run
// returns ctx.Err() and yields no output, even if every item succeeded. An
// empty input starts no workers and always yields an empty list.
//
// In case the wrapped node produces more then one output event, they will be
// aggregated into a list, and the final result will be a multi dimensional list.
// Outputs of nodes that the wrapped node ran with RunNode are not included.
//
// Intermediate non-output events emitted by the wrapped node are suppressed.
func (n *ParallelWorker) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		cancelCtx, cancelFunc := ctx.WithAgentCancel()
		defer cancelFunc()
		workerCtx := ctx.WithAgentContext(cancelCtx)

		v := reflect.ValueOf(input)
		if v.Kind() != reflect.Slice {
			yield(nil, fmt.Errorf("parallel worker %s expects a slice input, got %T", n.Name(), input))
			return
		}

		nItems := v.Len()
		if nItems == 0 {
			// Yield an empty list as output
			event := session.NewEvent(ctx, ctx.InvocationID())
			event.Output = []any{}
			yield(event, nil)
			return
		}

		outputs := make([]any, nItems)
		var wg sync.WaitGroup
		wg.Add(nItems)

		var sem chan struct{}
		if n.maxConcurrency > 0 {
			sem = make(chan struct{}, n.maxConcurrency)
		}

		resCh := make(chan workerResult, nItems)

		// reportFailure cancels the remaining workers. runWorker calls it
		// synchronously, before releasing its semaphore slot (see below).
		var reportOnce sync.Once
		var firstErr error
		reportFailure := func(err error) {
			reportOnce.Do(func() {
				firstErr = err
				cancelFunc()
			})
		}

		// Branch isolation: derive a per-item sub-branch so each
		// worker's wrapped node sees an isolated event history (the
		// LLM flow's history filter scopes by branch prefix). Items
		// 0..N-1 receive sub-branches name@1..name@N.
		parentBranch := workerCtx.Branch()
		wrappedName := n.wrapped.Name()

		for i := range nItems {
			item := v.Index(i).Interface()

			if sem != nil {
				select {
				case sem <- struct{}{}:
				case <-workerCtx.Done():
					wg.Done()
					continue
				}
				// Re-check with a default case: a plain two-case select
				// would pick randomly if cancellation raced the send above.
				select {
				case <-workerCtx.Done():
					<-sem
					wg.Done()
					continue
				default:
				}
			} else {
				select {
				case <-workerCtx.Done():
					wg.Done()
					continue
				default:
				}
			}

			itemBranch := deriveSubBranch(parentBranch, wrappedName+"@"+strconv.Itoa(i+1))

			itemCtx := workerCtx.WithDelta(&agent.CommonContextDelta{InvocationContextDelta: &agent.InvocationContextDelta{Branch: &itemBranch}})
			go n.runWorker(itemCtx, i, item, sem, resCh, &wg, reportFailure)
		}

		// Goroutine to close channel when all workers are done
		go func() {
			wg.Wait()
			close(resCh)
		}()

		for res := range resCh {
			if res.ev != nil {
				if out, ok := extractOutput(res.ev); ok {
					outputs[res.index] = out
				}
			}
		}

		// Items skipped at dispatch, and workers that return without an error
		// once ctx is done, report no failure, so firstErr stays nil. Without
		// this check Run would yield a partial or post-cancellation result as
		// a success.
		if firstErr == nil && ctx.Err() != nil {
			firstErr = ctx.Err()
		}
		if firstErr != nil {
			yield(nil, firstErr)
			return
		}

		// Yield the aggregated output
		event := session.NewEvent(ctx, ctx.InvocationID())
		event.Output = outputs
		yield(event, nil)
	}
}

type workerResult struct {
	index int
	ev    *session.Event
	err   error
}

func (n *ParallelWorker) runWorker(ctx agent.Context, idx int, item any, sem chan struct{}, resCh chan<- workerResult, wg *sync.WaitGroup, reportFailure func(error)) {
	defer wg.Done()
	defer func() {
		if sem != nil {
			<-sem
		}
	}()

	retryCfg := n.retryCfg
	failedAttempts := 0

	for {
		workerOutputs, runErr := n.runWrappedOnce(ctx, item)

		if runErr == nil {
			// On success populate the output event.
			resCh <- workerResult{index: idx, ev: makeWorkerOutputEvent(workerOutputs)}
			return
		}

		// Failure, check if the retry config is configured.
		// If so, follow the retry logic and repeat the execution of the wrapped node on failed input.
		failedAttempts++
		if ShouldRetry(retryCfg, runErr, failedAttempts) {
			delay := CalculateDelay(retryCfg, failedAttempts)
			select {
			case <-time.After(delay):
				continue
			case <-ctx.Done():
				// Cancellation while parked in the retry delay is a real
				// failure too: report it before releasing sem, exactly
				// like the exhausted-attempts path below. Without this,
				// firstErr stays nil unless some other worker happens to
				// report first, so a cancellation landing here can be
				// silently dropped and the whole run yields success with
				// a nil output for this item.
				reportFailure(ctx.Err())
				resCh <- workerResult{index: idx, err: ctx.Err()}
				return
			}
		}

		// Cannot retry or exhausted attempts: report before releasing sem.
		reportFailure(runErr)
		resCh <- workerResult{index: idx, err: runErr}
		return
	}
}

// runWrappedOnce runs the wrapped node once for item under its own
// invoke_node span, so each item and each retry attempt is a distinct
// span. Kept a separate function so the deferred span.end() fires per
// attempt instead of piling up across runWorker's retry loop. A panic in
// the wrapped node is recovered and reported as the attempt's error, so
// it does not escape the worker's goroutine and end the process.
func (n *ParallelWorker) runWrappedOnce(ctx agent.Context, item any) (outputs []any, err error) {
	span, ctx := startNodeSpan(ctx, n.wrapped)
	defer func() {
		if r := recover(); r != nil {
			// The panic value can carry anything the node held, and the run
			// error can reach REST clients and models: return a generic error,
			// and leave the value and the stack to recordPanic, which records
			// them on a span only when content capture allows it.
			name := n.wrapped.Name()
			err = fmt.Errorf("node %q panicked", name)
			span.recordPanic(err, fmt.Errorf("node %q panicked: %v\nstack: %s", name, r, debug.Stack()))
		} else {
			span.recordError(err, nil)
		}
		span.end()
	}()

	for ev, runErr := range n.wrapped.Run(ctx, item) {
		if runErr != nil {
			err = runErr
			break
		}
		if out, ok := n.itemOutput(ctx, ev); ok {
			outputs = append(outputs, out)
		}
	}
	return outputs, err
}

// itemOutput returns the output that ev adds to the item's result, if any.
//
// As in the scheduler, the output of a node that the wrapped node ran with
// RunNode does not count: it is that node's result. A wrapped node that hands
// it on (WithUseAsOutput) says so on its own completion event.
//
// An AgentNode is different. It emits no output of its own for a workflow
// agent, so the outputs of the agent's nodes are the item's result.
func (n *ParallelWorker) itemOutput(ctx agent.Context, ev *session.Event) (any, bool) {
	if _, isAgent := n.wrapped.(*AgentNode); !isAgent && ev != nil && ev.NodeInfo != nil {
		if path := ev.NodeInfo.Path; path != "" && path != ctx.Path() && path != n.wrapped.Name() {
			return nil, false
		}
		if out, delegated := completedDelegatedOutput(ev); delegated {
			return out, out != nil
		}
	}
	return extractOutput(ev)
}

func makeWorkerOutputEvent(outputs []any) *session.Event {
	if len(outputs) == 0 {
		return nil
	}
	var output any
	if len(outputs) == 1 {
		output = outputs[0]
	} else {
		output = outputs
	}
	return &session.Event{Output: output}
}

func extractOutput(ev *session.Event) (any, bool) {
	if ev == nil {
		return nil, false
	}
	if ev.Output != nil {
		return ev.Output, true
	}
	return nil, false
}
