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

package codeexecution

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/session"
)

func newTestSession(t *testing.T) (session.Service, session.Session) {
	t.Helper()
	svc := session.InMemoryService()
	resp, err := svc.Create(context.Background(), &session.CreateRequest{
		AppName:   "test-app",
		UserID:    "test-user",
		SessionID: "test-session",
	})
	if err != nil {
		t.Fatalf("failed to create session: %v", err)
	}
	return svc, resp.Session
}

func TestCodeExecutionContext_Lifecycle(t *testing.T) {
	_, sess := newTestSession(t)
	ctx := NewCodeExecutionContext(sess.State())

	if got := ctx.ExecutionID(); got != "" {
		t.Fatalf("ExecutionID() = %q, want empty", got)
	}

	ctx.SetExecutionID("exec-123")
	if got := ctx.ExecutionID(); got != "exec-123" {
		t.Fatalf("ExecutionID() = %q, want %q", got, "exec-123")
	}

	// Reload from session state to verify persistence.
	reloaded := NewCodeExecutionContext(sess.State())
	if got := reloaded.ExecutionID(); got != "exec-123" {
		t.Fatalf("reloaded.ExecutionID() = %q, want %q", got, "exec-123")
	}

	ctx.AddProcessedFileNames("a.csv", "b.csv", "a.csv", "")
	if diff := cmp.Diff([]string{"a.csv", "b.csv"}, ctx.ProcessedFileNames()); diff != "" {
		t.Fatalf("ProcessedFileNames mismatch (-want +got):\n%s", diff)
	}

	// Mutating the returned slice must not affect internal state.
	gotNames := ctx.ProcessedFileNames()
	gotNames[0] = "mutated.csv"
	if diff := cmp.Diff([]string{"a.csv", "b.csv"}, ctx.ProcessedFileNames()); diff != "" {
		t.Fatalf("ProcessedFileNames mutated via caller slice (-want +got):\n%s", diff)
	}

	ctx.ClearInputFiles()
	if got := ctx.ProcessedFileNames(); len(got) != 0 {
		t.Fatalf("ProcessedFileNames after ClearInputFiles = %v, want empty", got)
	}

	// Error count lifecycle.
	if got := ctx.ErrorCount("inv-1"); got != 0 {
		t.Fatalf("ErrorCount = %d, want 0", got)
	}
	ctx.IncrementErrorCount("inv-1")
	ctx.IncrementErrorCount("inv-1")
	if got := ctx.ErrorCount("inv-1"); got != 2 {
		t.Fatalf("ErrorCount = %d, want 2", got)
	}
	if got := ctx.ErrorCount("inv-2"); got != 0 {
		t.Fatalf("ErrorCount(inv-2) = %d, want 0", got)
	}
	ctx.ResetErrorCount("inv-1")
	if got := ctx.ErrorCount("inv-1"); got != 0 {
		t.Fatalf("ErrorCount after reset = %d, want 0", got)
	}

	// Execution results recording.
	ctx.UpdateCodeExecutionResult("inv-1", "print(1)", "1\n", "")
	ctx.UpdateCodeExecutionResult("inv-1", "print(2)", "2\n", "")
	raw, err := sess.State().Get(codeExecutionResultsKey)
	if err != nil {
		t.Fatalf("failed to read %s from state: %v", codeExecutionResultsKey, err)
	}
	results, ok := raw.(map[string][]map[string]any)
	if !ok {
		t.Fatalf("unexpected results type %T", raw)
	}
	if len(results["inv-1"]) != 2 {
		t.Fatalf("len(results[inv-1]) = %d, want 2", len(results["inv-1"]))
	}
	if results["inv-1"][0]["result"] != "1\n" || results["inv-1"][1]["result"] != "2\n" {
		t.Fatalf("unexpected recorded results: %#v", results["inv-1"])
	}
}

func TestCodeExecutionContext_StateDeltaIsDeepCopied(t *testing.T) {
	svc, sess := newTestSession(t)
	ceCtx := NewCodeExecutionContext(sess.State())
	ceCtx.SetExecutionID("exec-1")
	ceCtx.AddProcessedFileNames("data.csv")

	delta := ceCtx.GetStateDelta()

	// Append the delta to the session service just like the runner does.
	ev := session.NewEvent(context.Background(), "inv-1")
	ev.Author = "agent"
	ev.Actions.StateDelta = delta
	if err := svc.AppendEvent(context.Background(), sess, ev); err != nil {
		t.Fatalf("AppendEvent failed: %v", err)
	}

	// Later mutations on ceCtx must NOT mutate the previously emitted delta
	// or the stored session copy.
	ceCtx.SetExecutionID("exec-2")
	ceCtx.AddProcessedFileNames("second.csv")

	storedCtxMap, ok := delta[contextKey].(map[string]any)
	if !ok {
		t.Fatalf("delta[%q] has unexpected type %T", contextKey, delta[contextKey])
	}
	if got := storedCtxMap[sessionIDKey]; got != "exec-1" {
		t.Fatalf("previously emitted delta mutated: sessionID = %v, want exec-1", got)
	}
	if diff := cmp.Diff([]string{"data.csv"}, decodeStringSlice(storedCtxMap[processedFileNamesKey])); diff != "" {
		t.Fatalf("previously emitted delta processed files mutated (-want +got):\n%s", diff)
	}
}

func TestCodeExecutionContext_JSONRoundTripDecoding(t *testing.T) {
	_, sess := newTestSession(t)

	// Simulate state reloaded from a JSON-backed session store (float64 / []any).
	if err := sess.State().Set(contextKey, map[string]any{
		sessionIDKey:          "exec-json",
		processedFileNamesKey: []any{"sales.csv", "users.csv"},
	}); err != nil {
		t.Fatalf("Set contextKey failed: %v", err)
	}
	if err := sess.State().Set(errorCountKeyPrefix, map[string]any{
		"inv-float": float64(2),
		"inv-num":   json.Number("3"),
	}); err != nil {
		t.Fatalf("Set errorCountKeyPrefix failed: %v", err)
	}
	if err := sess.State().Set(codeExecutionResultsKey, map[string]any{
		"inv-1": []any{
			map[string]any{"code": "print(1)", "result": "1\n", "stderr": ""},
		},
	}); err != nil {
		t.Fatalf("Set codeExecutionResultsKey failed: %v", err)
	}

	ceCtx := NewCodeExecutionContext(sess.State())
	if got := ceCtx.ExecutionID(); got != "exec-json" {
		t.Fatalf("ExecutionID() = %q, want exec-json", got)
	}
	if diff := cmp.Diff([]string{"sales.csv", "users.csv"}, ceCtx.ProcessedFileNames()); diff != "" {
		t.Fatalf("ProcessedFileNames mismatch (-want +got):\n%s", diff)
	}
	if got := ceCtx.ErrorCount("inv-float"); got != 2 {
		t.Fatalf("ErrorCount(inv-float) = %d, want 2", got)
	}
	if got := ceCtx.ErrorCount("inv-num"); got != 3 {
		t.Fatalf("ErrorCount(inv-num) = %d, want 3", got)
	}
	ceCtx.UpdateCodeExecutionResult("inv-1", "print(2)", "2\n", "")
	raw, err := sess.State().Get(codeExecutionResultsKey)
	if err != nil {
		t.Fatalf("Get results failed: %v", err)
	}
	results := raw.(map[string][]map[string]any)
	if len(results["inv-1"]) != 2 {
		t.Fatalf("len(results[inv-1]) = %d, want 2", len(results["inv-1"]))
	}
}

func TestCodeExecutionContext_ConcurrentSafety(t *testing.T) {
	svc, sess := newTestSession(t)
	const workers = 6
	const iterations = 25

	var wg sync.WaitGroup
	// Concurrent session GET + JSON encoding (like REST handler reads).
	stopReader := make(chan struct{})
	readerDone := make(chan struct{})
	go func() {
		defer close(readerDone)
		for {
			select {
			case <-stopReader:
				return
			default:
				got, err := svc.Get(context.Background(), &session.GetRequest{
					AppName:   "test-app",
					UserID:    "test-user",
					SessionID: "test-session",
				})
				if err != nil {
					continue
				}
				snapshot := maps.Collect(got.Session.State().All())
				if _, err := json.Marshal(snapshot); err != nil {
					t.Errorf("json.Marshal snapshot failed: %v", err)
					return
				}
			}
		}
	}()

	for w := range workers {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			for i := range iterations {
				ceCtx := NewCodeExecutionContext(sess.State())
				ceCtx.SetExecutionID(fmt.Sprintf("exec-%d-%d", workerID, i))
				ceCtx.AddProcessedFileNames(fmt.Sprintf("file-%d-%d.csv", workerID, i))
				ceCtx.IncrementErrorCount("shared-inv")
				ceCtx.UpdateCodeExecutionResult("shared-inv", "print(1)", "1\n", "")
				if i%3 == 0 {
					ceCtx.ResetErrorCount("shared-inv")
				}
				ev := session.NewEvent(context.Background(), "shared-inv")
				ev.Author = fmt.Sprintf("worker-%d", workerID)
				ev.Actions.StateDelta = ceCtx.GetStateDelta()
				if err := svc.AppendEvent(context.Background(), sess, ev); err != nil {
					t.Errorf("AppendEvent failed: %v", err)
				}
			}
		}(w)
	}

	wg.Wait()
	close(stopReader)
	<-readerDone
}

func TestCodeExecutionContext_NilSessionState(t *testing.T) {
	ceCtx := NewCodeExecutionContext(nil)
	ceCtx.SetExecutionID("ephemeral")
	ceCtx.AddProcessedFileNames("f.csv")
	ceCtx.IncrementErrorCount("inv")
	ceCtx.ResetErrorCount("inv")
	ceCtx.UpdateCodeExecutionResult("inv", "x", "y", "")

	if got := ceCtx.ExecutionID(); got != "ephemeral" {
		t.Fatalf("ExecutionID() = %q, want ephemeral", got)
	}
	if diff := cmp.Diff([]string{"f.csv"}, ceCtx.ProcessedFileNames()); diff != "" {
		t.Fatalf("ProcessedFileNames mismatch (-want +got):\n%s", diff)
	}
	if got := ceCtx.ErrorCount("inv"); got != 0 {
		t.Fatalf("ErrorCount() = %d, want 0", got)
	}
}
