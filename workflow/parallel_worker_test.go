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

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/session"
)

var upperNode = NewFunctionNode("upper", func(ctx agent.Context, input string) (string, error) {
	return strings.ToUpper(input), nil
}, defaultNodeConfig)

func TestParallelWorker_Run(t *testing.T) {
	tests := []struct {
		name           string
		maxConcurrency int
		input          any
		wrapped        Node
		wantOutput     []any
		wantErr        bool
		errSubstr      string
	}{
		{
			name:           "Success",
			maxConcurrency: 0,
			input:          []any{"a", "b", "c"},
			wrapped:        upperNode,
			wantOutput:     []any{"A", "B", "C"},
			wantErr:        false,
		},
		{
			name:           "NodeThatRunsAChildOutsideWorkflow",
			maxConcurrency: 0,
			input:          []any{"a", "b"},
			wrapped: NewDynamicNode("shout", func(ctx agent.Context, in string, _ func(*session.Event) error) (string, error) {
				out, err := RunNode[string](ctx, upperNode, in)
				return out + "!", err
			}, defaultNodeConfig),
			wantOutput: []any{"A!", "B!"},
		},
		{
			name:           "EmptyList",
			maxConcurrency: 0,
			input:          []any{},
			wrapped:        upperNode,
			wantOutput:     []any{},
			wantErr:        false,
		},
		{
			name:           "InvalidInput_NotSlice",
			maxConcurrency: 0,
			input:          "not a slice",
			wrapped:        upperNode,
			wantErr:        true,
			errSubstr:      "expects a slice input",
		},
		{
			name:           "WorkerError",
			maxConcurrency: 0,
			input:          []any{"a", "b", "c"},
			wrapped: NewFunctionNode("error_node", func(ctx agent.Context, input string) (string, error) {
				if input == "b" {
					return "", errors.New("failed on b")
				}
				return input, nil
			}, defaultNodeConfig),
			wantErr:   true,
			errSubstr: "failed on b",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pw, err := NewParallelWorker("parallel", tc.wrapped, tc.maxConcurrency, defaultNodeConfig)
			if err != nil {
				t.Fatal(err)
			}

			mockCtx := newMockCtx(t)
			exCtx := agent.NewContext(mockCtx)
			events := pw.Run(exCtx, tc.input)

			var gotOutput []any
			var gotErr error

			for ev, err := range events {
				if err != nil {
					gotErr = err
					break
				}
				if out, ok := extractOutput(ev); ok {
					gotOutput = out.([]any)
				}
			}

			if tc.wantErr {
				if gotErr == nil {
					t.Fatal("expected error, got nil")
				}
				if tc.errSubstr != "" && !strings.Contains(gotErr.Error(), tc.errSubstr) {
					t.Errorf("expected error containing %q, got %v", tc.errSubstr, gotErr)
				}
			} else {
				if gotErr != nil {
					t.Fatalf("unexpected error: %v", gotErr)
				}
				if diff := cmp.Diff(tc.wantOutput, gotOutput); diff != "" {
					t.Errorf("output mismatch (-want +got):\n%s", diff)
				}
			}
		})
	}
}

func TestParallelWorker_Concurrency(t *testing.T) {
	var counter atomic.Int32
	blockCh := make(chan struct{})

	startedCh := make(chan struct{}, 4)
	wrapped := NewFunctionNode("blocking", func(ctx agent.Context, input int) (int, error) {
		counter.Add(1)
		startedCh <- struct{}{}
		<-blockCh
		return input, nil
	}, defaultNodeConfig)

	pw, err := NewParallelWorker("parallel", wrapped, 2, defaultNodeConfig)
	if err != nil {
		t.Fatal(err)
	}

	mockCtx := newMockCtx(t)
	exCtx := agent.NewContext(mockCtx)
	input := []any{1, 2, 3, 4}

	done := make(chan struct{})
	go func() {
		for range pw.Run(exCtx, input) { //nolint:errcheck // this drain only releases the workers; concurrency is asserted through startedCh
		}
		close(done)
	}()

	// Wait for 2 workers to start.
	// We expect at most 2 workers to start because maxConcurrency is 2.
	<-startedCh
	<-startedCh

	c := counter.Load()
	if c != 2 {
		t.Errorf("expected counter to be 2, got %d", c)
	}

	// Verify no 3rd worker started
	select {
	case <-startedCh:
		t.Error("expected only 2 workers to start, but more did")
	default:
	}

	// Unblock workers
	close(blockCh)

	// Wait for completion
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for execution to complete")
	}

	// After unblocking, all workers should have run
	c = counter.Load()
	if c != 4 {
		t.Errorf("expected final counter to be 4, got %d", c)
	}
}

func TestParallelWorker_SuppressIntermediateEvents(t *testing.T) {
	wrapped := NewFunctionNode("wrapped", func(ctx agent.Context, input any) (any, error) { return input, nil }, defaultNodeConfig)

	pw, err := NewParallelWorker("parallel", wrapped, 0, defaultNodeConfig)
	if err != nil {
		t.Fatal(err)
	}

	mockCtx := newMockCtx(t)
	exCtx := agent.NewContext(mockCtx)
	input := []any{1, 2}

	events := pw.Run(exCtx, input)

	nonOutputCount := 0
	hasAggregatedOutput := false

	for ev, err := range events {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if out, ok := extractOutput(ev); ok {
			hasAggregatedOutput = true
			wantOutput := []any{1, 2}
			if diff := cmp.Diff(wantOutput, out); diff != "" {
				t.Errorf("output mismatch (-want +got):\n%s", diff)
			}
		} else if ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].Text == "progress" {
			nonOutputCount++
		}
	}

	if nonOutputCount != 0 {
		t.Errorf("expected 0 progress events, got %d", nonOutputCount)
	}
	if !hasAggregatedOutput {
		t.Error("expected final aggregated output event")
	}
}

func TestParallelWorker_WorkflowIntegration(t *testing.T) {
	splitFn := func(ctx agent.Context, input string) ([]any, error) {
		parts := strings.Split(input, ",")
		var res []any
		for _, p := range parts {
			res = append(res, p)
		}
		return res, nil
	}
	splitNode := NewFunctionNode("split", splitFn, defaultNodeConfig)

	pw, err := NewParallelWorker("parallel", upperNode, 0, defaultNodeConfig)
	if err != nil {
		t.Fatal(err)
	}

	joinFn := func(ctx agent.Context, input []any) (string, error) {
		var strs []string
		for _, v := range input {
			strs = append(strs, v.(string))
		}
		return strings.Join(strs, ":"), nil
	}
	joinNode := NewFunctionNode("join", joinFn, defaultNodeConfig)

	edges := []Edge{
		{From: Start, To: splitNode},
		{From: splitNode, To: pw},
		{From: pw, To: joinNode},
	}

	w := mustNew(t, edges)

	mockCtx := newMockCtx(t)
	mockCtx.userContent = &genai.Content{
		Parts: []*genai.Part{{Text: "a,b,c"}},
	}

	events := w.Run(mockCtx)

	var lastOutput any
	for ev, err := range events {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if out, ok := extractOutput(ev); ok {
			lastOutput = out
		}
	}

	wantOutput := "A:B:C"
	if lastOutput != wantOutput {
		t.Errorf("expected output %q, got %v", wantOutput, lastOutput)
	}
}

func TestNewParallelWorker_ErrorOnWrappedRetryConfig(t *testing.T) {
	wrapped := NewFunctionNode("wrapped", func(ctx agent.Context, input any) (any, error) { return input, nil }, NodeConfig{RetryConfig: DefaultRetryConfig()})

	_, err := NewParallelWorker("parallel", wrapped, 0, defaultNodeConfig)
	if err == nil {
		t.Fatal("expected error when wrapped node has RetryConfig, got nil")
	}
	if !strings.Contains(err.Error(), "cannot have RetryConfig") {
		t.Errorf("expected error containing 'cannot have RetryConfig', got %v", err)
	}
}

func TestParallelWorker_Retry(t *testing.T) {
	var mu sync.Mutex
	attempts := make(map[string]int)

	wrapped := NewFunctionNode("retry_node", func(ctx agent.Context, input string) (string, error) {
		mu.Lock()
		attempts[input]++
		count := attempts[input]
		mu.Unlock()

		if input == "b" && count <= 2 {
			return "", errors.New("temporary failure")
		}
		return input, nil
	}, defaultNodeConfig)

	rc := DefaultRetryConfig()
	rc.MaxAttempts = 3
	rc.InitialDelay = 0
	rc.MaxDelay = 0
	rc.Jitter = 0
	rc.ShouldRetry = func(err error) bool { return true }

	pw, err := NewParallelWorker("parallel", wrapped, 0, NodeConfig{RetryConfig: rc})
	if err != nil {
		t.Fatal(err)
	}

	mockCtx := newMockCtx(t)
	exCtx := agent.NewContext(mockCtx)
	input := []any{"a", "b"}

	events := pw.Run(exCtx, input)

	var gotOutput []any
	var gotErr error

	for ev, err := range events {
		if err != nil {
			gotErr = err
			break
		}
		if out, ok := extractOutput(ev); ok {
			gotOutput = out.([]any)
		}
	}

	if gotErr != nil {
		t.Fatalf("unexpected error: %v", gotErr)
	}

	wantOutput := []any{"a", "b"}
	if diff := cmp.Diff(wantOutput, gotOutput); diff != "" {
		t.Errorf("output mismatch (-want +got):\n%s", diff)
	}

	mu.Lock()
	countA := attempts["a"]
	countB := attempts["b"]
	mu.Unlock()

	if countA != 1 {
		t.Errorf("expected 1 attempt for 'a', got %d", countA)
	}
	if countB != 3 {
		t.Errorf("expected 3 attempts for 'b', got %d", countB)
	}
}

func TestParallelWorker_FailFast(t *testing.T) {
	var workerCCancelled atomic.Int32
	cancelledCh := make(chan struct{})

	wrapped := NewFunctionNode("fail_fast_node", func(ctx agent.Context, input string) (string, error) {
		if input == "b" {
			return "", errors.New("error b")
		}
		if input == "c" {
			// Block until canceled
			<-ctx.Done()
			workerCCancelled.Store(1)
			close(cancelledCh)
			return "", ctx.Err()
		}
		return input, nil
	}, defaultNodeConfig)

	pw, err := NewParallelWorker("parallel", wrapped, 0, defaultNodeConfig)
	if err != nil {
		t.Fatal(err)
	}

	mockCtx := newMockCtx(t)
	input := []any{"a", "b", "c"}
	exCtx := agent.NewContext(mockCtx)
	events := pw.Run(exCtx, input)

	var gotErr error
	for _, err := range events {
		if err != nil {
			gotErr = err
			break
		}
	}

	if gotErr == nil {
		t.Fatal("expected error, got nil")
	}

	if gotErr.Error() != "error b" {
		t.Errorf("expected error 'error b', got %v", gotErr)
	}

	// Wait for worker C to observe cancellation
	select {
	case <-cancelledCh:
		// Good
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for worker C to be canceled")
	}

	if workerCCancelled.Load() != 1 {
		t.Error("expected worker c to be canceled")
	}
}

func TestParallelWorker_CancelDuringExecution(t *testing.T) {
	blockCh := make(chan struct{})
	startedCh := make(chan struct{}, 2)
	wrapped := NewFunctionNode("blocking", func(ctx agent.Context, input any) (any, error) {
		startedCh <- struct{}{}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-blockCh:
			return input, nil
		}
	}, defaultNodeConfig)

	pw, err := NewParallelWorker("parallel", wrapped, 0, defaultNodeConfig)
	if err != nil {
		t.Fatal(err)
	}

	// TODO(kdroste): refactor underlying context
	ctx, cancel := context.WithCancel(t.Context())
	mockCtx := &MockInvocationContext{Context: ctx}
	exCtx := agent.NewContext(mockCtx)
	input := []any{1, 2}

	done := make(chan struct{})
	var gotErr error
	var hasFinalResult bool

	go func() {
		for ev, err := range pw.Run(exCtx, input) {
			if err != nil {
				gotErr = err
			}
			if _, ok := extractOutput(ev); ok {
				hasFinalResult = true
			}
		}
		close(done)
	}()

	// Wait for workers to start before canceling
	<-startedCh
	<-startedCh
	cancel()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for cancellation to complete")
	}

	if gotErr == nil {
		t.Error("expected error on cancellation, got nil")
	}
	if !errors.Is(gotErr, context.Canceled) {
		t.Errorf("expected context.Canceled, got %v", gotErr)
	}
	if hasFinalResult {
		t.Error("expected no final result to be yielded")
	}

	close(blockCh)
}

func TestParallelWorker_CancelDuringRetryDelay(t *testing.T) {
	// jjsasha63's finding on #1239: runWorker's retry-delay select only
	// calls reportFailure on the "cannot retry or exhausted attempts" path,
	// not on the `case <-ctx.Done()` arm inside the delay wait. A worker
	// parked in that delay when the top-level context is canceled sends
	// workerResult{err: ctx.Err()} straight to resCh without ever setting
	// firstErr, and the aggregation loop only reads res.ev, never res.err,
	// so a cancellation that lands here is silently dropped: nil error, nil
	// output for that item.
	wrapped := NewFunctionNode("always_fails", func(ctx agent.Context, input any) (any, error) {
		return nil, errors.New("boom")
	}, defaultNodeConfig)

	rc := DefaultRetryConfig()
	rc.MaxAttempts = 5
	rc.InitialDelay = 2 * time.Second
	rc.MaxDelay = 2 * time.Second
	rc.Jitter = 0
	rc.ShouldRetry = func(err error) bool { return true }

	pw, err := NewParallelWorker("parallel", wrapped, 0, NodeConfig{RetryConfig: rc})
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	mockCtx := &MockInvocationContext{Context: ctx}
	exCtx := agent.NewContext(mockCtx)
	input := []any{1}

	done := make(chan struct{})
	var gotErr error
	var hasFinalResult bool

	go func() {
		for ev, err := range pw.Run(exCtx, input) {
			if err != nil {
				gotErr = err
			}
			if _, ok := extractOutput(ev); ok {
				hasFinalResult = true
			}
		}
		close(done)
	}()

	// The single attempt fails immediately (well inside InitialDelay), so
	// by the time we cancel, the worker is parked in the retry select
	// waiting on time.After(2s), not mid-attempt.
	time.Sleep(300 * time.Millisecond)
	cancel()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for cancellation during retry delay to complete")
	}

	if gotErr == nil {
		t.Fatal("expected error on cancellation during retry delay, got nil")
	}
	if !errors.Is(gotErr, context.Canceled) {
		t.Errorf("expected context.Canceled, got %v", gotErr)
	}
	if hasFinalResult {
		t.Error("expected no final result to be yielded when cancelled mid-retry")
	}
}

// ignoresCancellation returns a node function that waits for its context to
// end and then succeeds, like a wrapped node that does not check ctx.Err().
func ignoresCancellation(started chan<- struct{}) func(agent.Context, int) (int, error) {
	return func(ctx agent.Context, input int) (int, error) {
		if started != nil {
			started <- struct{}{}
		}
		<-ctx.Done()
		return input, nil
	}
}

func TestParallelWorker_CancelDuringDispatch(t *testing.T) {
	// With maxConcurrency 1, items 2 and 3 are still waiting for a slot when
	// the caller cancels. The dispatch loop skips them without reporting an
	// error, and item 1 succeeds, so no worker reports a failure.
	started := make(chan struct{}, 1)
	wrapped := NewFunctionNode("ignores_cancellation", ignoresCancellation(started), defaultNodeConfig)

	pw, err := NewParallelWorker("parallel", wrapped, 1, defaultNodeConfig)
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	exCtx := agent.NewContext(&MockInvocationContext{Context: ctx})

	done := make(chan struct{})
	var gotErr error
	var gotOutput any
	go func() {
		for ev, err := range pw.Run(exCtx, []any{1, 2, 3}) {
			if err != nil {
				gotErr = err
			}
			if out, ok := extractOutput(ev); ok {
				gotOutput = out
			}
		}
		close(done)
	}()

	<-started
	cancel()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for cancellation during dispatch to complete")
	}

	if !errors.Is(gotErr, context.Canceled) {
		t.Errorf("Run() error = %v, want %v", gotErr, context.Canceled)
	}
	if gotOutput != nil {
		t.Errorf("Run() yielded output %v, want none", gotOutput)
	}
}

func TestParallelWorker_CancelAfterDispatch(t *testing.T) {
	// Every item is running when the caller cancels, and each one then
	// returns no output and no error. No item is skipped at dispatch and no
	// worker reports a failure.
	started := make(chan struct{}, 3)
	wrapped := NewFunctionNode("no_output_on_cancel", func(ctx agent.Context, input int) (any, error) {
		started <- struct{}{}
		<-ctx.Done()
		return nil, nil
	}, defaultNodeConfig)

	pw, err := NewParallelWorker("parallel", wrapped, 0, defaultNodeConfig)
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	exCtx := agent.NewContext(&MockInvocationContext{Context: ctx})

	done := make(chan struct{})
	var gotErr error
	var gotOutput any
	go func() {
		for ev, err := range pw.Run(exCtx, []any{1, 2, 3}) {
			if err != nil {
				gotErr = err
			}
			if out, ok := extractOutput(ev); ok {
				gotOutput = out
			}
		}
		close(done)
	}()

	for range 3 {
		<-started
	}
	cancel()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for cancellation after dispatch to complete")
	}

	if !errors.Is(gotErr, context.Canceled) {
		t.Errorf("Run() error = %v, want %v", gotErr, context.Canceled)
	}
	if gotOutput != nil {
		t.Errorf("Run() yielded output %v, want none", gotOutput)
	}
}

func TestParallelWorker_FailureBeforeCancelIsReturned(t *testing.T) {
	// Item 1 fails and cancels item 2. The caller cancels only after that,
	// while item 2 is still running, so the failure has to win over
	// ctx.Err(). Item 1 fails only once item 2 has started, because the
	// dispatch loop skips any item it has not reached by then.
	errBoom := errors.New("boom")
	item2Started := make(chan struct{})
	sawFailFast := make(chan struct{})
	release := make(chan struct{})
	wrapped := NewFunctionNode("fails_then_cancels", func(ctx agent.Context, input int) (int, error) {
		if input == 1 {
			<-item2Started
			return 0, errBoom
		}
		close(item2Started)
		<-ctx.Done()
		close(sawFailFast)
		<-release
		return input, nil
	}, defaultNodeConfig)

	pw, err := NewParallelWorker("parallel", wrapped, 0, defaultNodeConfig)
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	exCtx := agent.NewContext(&MockInvocationContext{Context: ctx})

	done := make(chan struct{})
	var gotErr error
	go func() {
		for _, err := range pw.Run(exCtx, []any{1, 2}) {
			if err != nil {
				gotErr = err
			}
		}
		close(done)
	}()

	select {
	case <-sawFailFast:
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for item 1's failure to cancel item 2")
	}
	cancel()
	close(release)

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for Run to return")
	}

	if !errors.Is(gotErr, errBoom) {
		t.Errorf("Run() error = %v, want %v", gotErr, errBoom)
	}
}

func TestParallelWorker_TimeoutDuringDispatchInWorkflow(t *testing.T) {
	// The node timeout cancels the ParallelWorker while the workflow's own
	// context stays live, so the scheduler is not draining and would pass a
	// partial result on to the caller. Whether it does depends on a select
	// in runNode, so the scenario runs several times.
	for range 20 {
		itemsNode := NewFunctionNode("items", func(ctx agent.Context, input any) ([]any, error) {
			return []any{1, 2, 3}, nil
		}, defaultNodeConfig)
		wrapped := NewFunctionNode("ignores_cancellation", ignoresCancellation(nil), defaultNodeConfig)
		pw, err := NewParallelWorker("parallel", wrapped, 1, NodeConfig{Timeout: 10 * time.Millisecond})
		if err != nil {
			t.Fatal(err)
		}
		w := mustNew(t, []Edge{
			{From: Start, To: itemsNode},
			{From: itemsNode, To: pw},
		})

		var gotErr error
		for ev, err := range w.Run(newMockCtx(t)) {
			if err != nil {
				gotErr = err
			}
			if out, ok := extractOutput(ev); ok {
				if items, ok := out.([]any); ok && slices.Contains(items, nil) {
					t.Fatalf("workflow yielded partial ParallelWorker output %v after the node timed out", items)
				}
			}
		}
		if !errors.Is(gotErr, context.DeadlineExceeded) {
			t.Fatalf("workflow error = %v, want %v", gotErr, context.DeadlineExceeded)
		}
	}
}

func TestParallelWorker_ConcurrentMultiOutputOrder(t *testing.T) {
	releaseA := make(chan struct{})
	releaseB := make(chan struct{})
	releaseC := make(chan struct{})
	startedCh := make(chan struct{}, 3)

	wrapped := &delayedMultiOutputTestNode{
		releaseChans: map[string]chan struct{}{
			"a": releaseA,
			"b": releaseB,
			"c": releaseC,
		},
		startedCh: startedCh,
	}

	pw, err := NewParallelWorker("parallel", wrapped, 0, defaultNodeConfig)
	if err != nil {
		t.Fatal(err)
	}

	mockCtx := newMockCtx(t)
	exCtx := agent.NewContext(mockCtx)
	input := []any{"a", "b", "c"}

	done := make(chan struct{})
	var gotOutput []any
	go func() {
		events := pw.Run(exCtx, input)
		for ev, err := range events {
			if err != nil {
				t.Errorf("unexpected error: %v", err)
				return
			}
			if out, ok := extractOutput(ev); ok {
				gotOutput = out.([]any)
			}
		}
		close(done)
	}()

	// Wait for all workers to start
	<-startedCh
	<-startedCh
	<-startedCh

	// Release in reverse order to simulate out-of-order completion
	close(releaseC)
	close(releaseB)
	close(releaseA)

	<-done

	wantOutput := []any{
		[]any{"a", "a_2"},
		[]any{"b", "b_2"},
		[]any{"c", "c_2"},
	}

	if diff := cmp.Diff(wantOutput, gotOutput); diff != "" {
		t.Errorf("output mismatch (-want +got):\n%s", diff)
	}
}

type delayedMultiOutputTestNode struct {
	BaseNode
	releaseChans map[string]chan struct{}
	startedCh    chan struct{}
}

func (n *delayedMultiOutputTestNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		s := input.(string)

		if n.startedCh != nil {
			n.startedCh <- struct{}{}
		}
		if ch, ok := n.releaseChans[s]; ok {
			<-ch
		}

		ev1 := session.NewEvent(ctx, ctx.InvocationID())
		ev1.Output = s
		if !yield(ev1, nil) {
			return
		}

		ev2 := session.NewEvent(ctx, ctx.InvocationID())
		ev2.Output = fmt.Sprintf("%v_2", s)
		yield(ev2, nil)
	}
}

func (n *delayedMultiOutputTestNode) Name() string        { return "delayed_multi_output" }
func (n *delayedMultiOutputTestNode) Description() string { return "" }
func (n *delayedMultiOutputTestNode) Config() NodeConfig  { return defaultNodeConfig }

func TestParallelWorker_SchedulerDoesNotRetryOnFailure(t *testing.T) {
	var wrappedAttempts atomic.Int32

	wrapped := NewFunctionNode("worker", func(ctx agent.Context, input string) (string, error) {
		wrappedAttempts.Add(1)
		return "", errors.New("persistent failure")
	}, defaultNodeConfig)

	rc := DefaultRetryConfig()
	rc.MaxAttempts = 2
	rc.InitialDelay = 0
	rc.MaxDelay = 0
	rc.Jitter = 0

	pw, err := NewParallelWorker("parallel", wrapped, 0, NodeConfig{RetryConfig: rc})
	if err != nil {
		t.Fatal(err)
	}

	splitFn := func(ctx agent.Context, input string) ([]any, error) {
		return []any{input}, nil
	}
	splitNode := NewFunctionNode("split", splitFn, defaultNodeConfig)

	edges := []Edge{
		{From: Start, To: splitNode},
		{From: splitNode, To: pw},
	}

	w := mustNew(t, edges)

	mockCtx := newMockCtx(t)
	mockCtx.userContent = &genai.Content{
		Parts: []*genai.Part{{Text: "a"}},
	}

	events := w.Run(mockCtx)

	var gotErr error
	for _, err := range events {
		if err != nil {
			gotErr = err
			break
		}
	}

	if gotErr == nil {
		t.Fatal("expected error, got nil")
	}

	if wrappedAttempts.Load() != 2 {
		t.Errorf("expected 2 attempts for wrapped node, got %d (scheduler likely retried the node)", wrappedAttempts.Load())
	}
}

// TestParallelWorker_PerItemSpans: each item runs in its own invoke_node
// span (Error only on a genuine failure); a node that emits its own span
// is not double-wrapped.
func TestParallelWorker_PerItemSpans(t *testing.T) {
	tests := []struct {
		name         string
		wrapped      Node
		input        []any
		wantSpanName string
		wantCount    int
		wantStatus   codes.Code
	}{
		{
			name:         "one_span_per_item_on_success",
			wrapped:      upperNode,
			input:        []any{"a", "b", "c"},
			wantSpanName: "invoke_node upper",
			wantCount:    3,
			wantStatus:   codes.Unset,
		},
		{
			name:         "span_marked_error_on_failure",
			wrapped:      newErrYieldNode("w", errors.New("boom")),
			input:        []any{"x"},
			wantSpanName: "invoke_node w",
			wantCount:    1,
			wantStatus:   codes.Error,
		},
		{
			// Cancellation is control flow, not a failure: span stays Unset.
			name:         "control_flow_error_not_marked",
			wrapped:      newErrYieldNode("c", context.Canceled),
			input:        []any{"x"},
			wantSpanName: "invoke_node c",
			wantCount:    1,
			wantStatus:   codes.Unset,
		},
		{
			name: "wrapped_emitting_own_span_is_not_double_wrapped",
			wrapped: NewFunctionNode("agentish", func(ctx agent.Context, in string) (string, error) {
				return in, nil
			}, NodeConfig{EmitsOwnSpan: true}),
			input:     []any{"a", "b"},
			wantCount: 0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spanExp := tracetest.NewInMemoryExporter()
			telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spanExp)))

			pw, err := NewParallelWorker("parallel", tc.wrapped, 0, defaultNodeConfig)
			if err != nil {
				t.Fatal(err)
			}

			// Drain; span outcomes asserted below.
			for range pw.Run(agent.NewContext(newMockCtx(t)), tc.input) { //nolint:errcheck // a case may fail by design; the spans carry the outcome
			}

			spans := spanExp.GetSpans()
			if len(spans) != tc.wantCount {
				t.Fatalf("got %d spans, want %d", len(spans), tc.wantCount)
			}
			for _, s := range spans {
				if s.Name != tc.wantSpanName {
					t.Errorf("span name = %q, want %q", s.Name, tc.wantSpanName)
				}
				if s.Status.Code != tc.wantStatus {
					t.Errorf("span %q status = %v, want %v", s.Name, s.Status.Code, tc.wantStatus)
				}
			}
		})
	}
}

// TestParallelWorker_RetryEmitsSpanPerAttempt verifies each retry attempt
// gets its own span: a node that fails once then succeeds under
// RetryConfig produces two spans — the failed attempt marked Error, the
// successful retry Unset.
func TestParallelWorker_RetryEmitsSpanPerAttempt(t *testing.T) {
	spanExp := tracetest.NewInMemoryExporter()
	telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spanExp)))

	var attempts atomic.Int32
	wrapped := NewFunctionNode("flaky", func(ctx agent.Context, in string) (string, error) {
		if attempts.Add(1) == 1 {
			return "", errors.New("boom")
		}
		return in, nil
	}, defaultNodeConfig)

	rc := DefaultRetryConfig()
	rc.MaxAttempts = 2
	rc.InitialDelay = 0
	rc.MaxDelay = 0
	rc.Jitter = 0

	pw, err := NewParallelWorker("parallel", wrapped, 0, NodeConfig{RetryConfig: rc})
	if err != nil {
		t.Fatal(err)
	}

	for range pw.Run(agent.NewContext(newMockCtx(t)), []any{"x"}) { //nolint:errcheck // the first attempt fails by design; the spans below carry each attempt's outcome
	}

	spans := spanExp.GetSpans()
	if len(spans) != 2 {
		t.Fatalf("got %d spans, want 2 (one per attempt)", len(spans))
	}
	// Same node both attempts; assert the status multiset: one failed
	// (Error) + one successful retry (Unset).
	var errCount, unsetCount int
	for _, s := range spans {
		if s.Name != "invoke_node flaky" {
			t.Errorf("span name = %q, want %q", s.Name, "invoke_node flaky")
		}
		switch s.Status.Code {
		case codes.Error:
			errCount++
		case codes.Unset:
			unsetCount++
		}
	}
	if errCount != 1 || unsetCount != 1 {
		t.Errorf("status multiset = {Error:%d, Unset:%d}, want {Error:1, Unset:1}", errCount, unsetCount)
	}
}

// A panic in the wrapped node fails its item with the same generic error the
// scheduler reports (see TestScheduler_RunNodePanicDetailOnSpanOnly), instead
// of ending the process from the worker's goroutine. The attempt's span is
// marked failed with that error under every configuration, and the panic value
// and the stack are recorded on it only when content capture on spans is
// enabled. A wrapped node that emits its own span has a no-op invoke_node
// stand-in, so the record goes to a dedicated node_panic span.
func TestParallelWorker_PanicDetailOnSpanOnly(t *testing.T) {
	tests := []struct {
		name     string
		config   NodeConfig
		wantSpan string
	}{
		{"plain node records on its invoke_node span", defaultNodeConfig, "invoke_node boom"},
		{"EmitsOwnSpan node records on a dedicated node_panic span", NodeConfig{EmitsOwnSpan: true}, "node_panic"},
	}
	for _, capture := range []string{"", "EVENT_ONLY", "SPAN_ONLY"} {
		for _, tc := range tests {
			t.Run(fmt.Sprintf("capture=%q/%s", capture, tc.name), func(t *testing.T) {
				setSpanContentCapture(t, capture)
				spanExp := tracetest.NewInMemoryExporter()
				telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spanExp)))

				node := NewFunctionNode("boom", func(agent.Context, string) (string, error) {
					panic("secret-user-data-123")
				}, tc.config)
				pw, err := NewParallelWorker("parallel", node, 0, defaultNodeConfig)
				if err != nil {
					t.Fatal(err)
				}

				gotErr := drainErr(t, pw.Run(agent.NewContext(newMockCtx(t)), []any{"x"}))
				const wantErr = `node "boom" panicked`
				if gotErr.Error() != wantErr {
					t.Errorf("Run() error = %.200q, want %q", gotErr.Error(), wantErr)
				}

				spans := spanExp.GetSpans()
				if len(spans) != 1 {
					t.Fatalf("got %d spans, want 1", len(spans))
				}
				s := spans[0]
				if s.Name != tc.wantSpan || s.Status.Code != codes.Error || s.Status.Description != wantErr {
					t.Errorf("span %q status = %v %.200q, want span %q with status Error %q", s.Name, s.Status.Code, s.Status.Description, tc.wantSpan, wantErr)
				}
				// One exception event for the generic error, and one for the
				// panic detail when it is captured.
				wantExceptions := 1
				if capture == "SPAN_ONLY" {
					wantExceptions = 2
				}
				exceptions := 0
				for _, ev := range s.Events {
					if ev.Name == "exception" {
						exceptions++
					}
				}
				if exceptions != wantExceptions {
					t.Errorf("span %q has %d exception events, want %d", s.Name, exceptions, wantExceptions)
				}
				checkPanicDetailOnSpans(t, spans, "secret-user-data-123", capture == "SPAN_ONLY")
			})
		}
	}
}

// A panicked attempt is retried under RetryConfig like a failed one, so a
// later attempt can still complete the item.
func TestParallelWorker_RetriesPanickedAttempt(t *testing.T) {
	var attempts atomic.Int32
	wrapped := NewFunctionNode("flaky", func(ctx agent.Context, in string) (string, error) {
		if attempts.Add(1) == 1 {
			panic("boom")
		}
		return in, nil
	}, defaultNodeConfig)

	pw, err := NewParallelWorker("parallel", wrapped, 0, NodeConfig{RetryConfig: &RetryConfig{MaxAttempts: 2}})
	if err != nil {
		t.Fatal(err)
	}

	drain(t, pw.Run(agent.NewContext(newMockCtx(t)), []any{"x"}))
	if got := attempts.Load(); got != 2 {
		t.Errorf("got %d attempts, want 2", got)
	}
}

func TestParallelWorker_MaxConcurrencyFailFast(t *testing.T) {
	const nItems = 5
	var started atomic.Int32

	wrapped := NewFunctionNode("slow_or_fail", func(ctx agent.Context, input int) (int, error) {
		if input == 0 {
			return 0, errors.New("error 0")
		}
		started.Add(1)
		time.Sleep(50 * time.Millisecond)
		return input, nil
	}, defaultNodeConfig)

	// maxConcurrency=1 forces every item after the first to wait on the
	// dispatch loop's semaphore, which is exactly the path where fail-fast
	// cancellation must reach still-undispatched items.
	pw, err := NewParallelWorker("parallel", wrapped, 1, defaultNodeConfig)
	if err != nil {
		t.Fatal(err)
	}

	mockCtx := newMockCtx(t)
	exCtx := agent.NewContext(mockCtx)
	input := []any{0, 1, 2, 3, 4}

	var gotErr error
	done := make(chan struct{})
	go func() {
		defer close(done)
		for _, err := range pw.Run(exCtx, input) {
			if err != nil {
				gotErr = err
			}
		}
	}()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for execution to complete")
	}

	if gotErr == nil {
		t.Fatal("expected error, got nil")
	}
	if gotErr.Error() != "error 0" {
		t.Errorf("expected error 'error 0', got %v", gotErr)
	}

	// The item at index 0 fails immediately, before any other item has a
	// chance to run under maxConcurrency=1. Fail-fast cancellation should
	// stop the remaining items from ever being dispatched, so well under
	// nItems-1 of them should have started.
	if got := started.Load(); got >= nItems-1 {
		t.Errorf("started = %d, want well under %d (fail-fast should stop dispatch of items still waiting on the semaphore)", got, nItems-1)
	}
}
