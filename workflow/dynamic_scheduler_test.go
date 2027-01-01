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
	"iter"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	internalcontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/plugininternal/plugincontext"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/session"
)

func TestValidateCustomRunID(t *testing.T) {
	tests := []struct {
		id      string
		wantErr bool
	}{
		{"", true},    // empty
		{"123", true}, // purely numeric
		{"0", true},   // purely numeric
		{"a/b", true}, // contains /
		{"a@b", true}, // contains @
		{"order-7", false},
		{"abc", false},
		{"v2-attempt-3", false},
		{"7a", false}, // mixed
	}
	for _, tc := range tests {
		t.Run(tc.id, func(t *testing.T) {
			err := validateCustomRunID(tc.id)
			if (err != nil) != tc.wantErr {
				t.Errorf("validateCustomRunID(%q) err = %v, wantErr = %v", tc.id, err, tc.wantErr)
			}
			if err != nil && !errors.Is(err, ErrInvalidRunID) {
				t.Errorf("validateCustomRunID(%q) err = %v, want errors.Is ErrInvalidRunID", tc.id, err)
			}
		})
	}
}

func TestSubScheduler_Counter_AutoIncrementsPerChildName(t *testing.T) {
	sub := newDynamicSubScheduler(newTopLevelCtx(t), "parent", noopEmit)

	for i := 1; i <= 3; i++ {
		got, err := sub.ResolveByRunID("childA", "")
		if err != nil {
			t.Fatalf("resolveRunID childA #%d: %v", i, err)
		}
		if got != strconv.Itoa(i) {
			t.Errorf("childA #%d got %q, want %q", i, got, strconv.Itoa(i))
		}
	}
	// Independent counter per child name.
	got, _ := sub.ResolveByRunID("childB", "")
	if got != "1" {
		t.Errorf("childB first invocation got %q, want \"1\"", got)
	}
}

func TestSubScheduler_Counter_ConcurrentSafe(t *testing.T) {
	sub := newDynamicSubScheduler(newTopLevelCtx(t), "parent", noopEmit)
	const goroutines = 64

	var wg sync.WaitGroup
	seen := sync.Map{}
	for range goroutines {
		wg.Go(func() {
			id, err := sub.ResolveByRunID("worker", "")
			if err != nil {
				t.Errorf("resolveRunID: %v", err)
				return
			}
			if _, dup := seen.LoadOrStore(id, struct{}{}); dup {
				t.Errorf("duplicate run id %q", id)
			}
		})
	}
	wg.Wait()
}

func TestSubScheduler_Counter_CustomIDDoesNotIncrement(t *testing.T) {
	sub := newDynamicSubScheduler(newTopLevelCtx(t), "parent", noopEmit)

	if _, err := sub.ResolveByRunID("c", "order-1"); err != nil {
		t.Fatalf("custom id: %v", err)
	}
	got, _ := sub.ResolveByRunID("c", "")
	if got != "1" {
		t.Errorf("auto id after custom got %q, want \"1\" (custom must not bump counter)", got)
	}
}

func TestSubScheduler_RunNode_FreshExecution(t *testing.T) {
	child := newStubNode("greeter", "hello")
	var forwarded []*session.Event
	sub := newDynamicSubScheduler(newTopLevelCtx(t), "wf", func(ev *session.Event) error {
		forwarded = append(forwarded, ev)
		return nil
	})

	out, err := sub.RunNode(child, "world", runNodeOptions{})
	if err != nil {
		t.Fatalf("runNode: %v", err)
	}
	if out != "hello" {
		t.Errorf("output = %v, want \"hello\"", out)
	}
	if len(forwarded) != 1 {
		t.Fatalf("forwarded events = %d, want 1", len(forwarded))
	}
	if forwarded[0].Output != "hello" {
		t.Errorf("forwarded event Output = %v, want \"hello\"", forwarded[0].Output)
	}
}

func TestSubScheduler_RunNode_CustomIDInPath(t *testing.T) {
	child := newStubNode("processor", nil)
	sub := newDynamicSubScheduler(newTopLevelCtx(t), "wf", noopEmit)

	if _, err := sub.RunNode(child, nil, runNodeOptions{customRunID: "order-42"}); err != nil {
		t.Fatalf("runNode: %v", err)
	}
	// The child must have observed its agent.Context populated with the
	// composite path; verify via the stub's captured context.
	if got, want := child.lastPath, "wf/processor@order-42"; got != want {
		t.Errorf("child Path() = %q, want %q", got, want)
	}
}

func TestSubScheduler_RunNode_HITLReturnsInterrupted(t *testing.T) {
	child := newRequestInputNode("asker", "approve?")
	var forwarded []*session.Event
	sub := newDynamicSubScheduler(newTopLevelCtx(t), "wf", func(ev *session.Event) error {
		forwarded = append(forwarded, ev)
		return nil
	})

	_, err := sub.RunNode(child, nil, runNodeOptions{})
	if !errors.Is(err, ErrNodeInterrupted) {
		t.Fatalf("err = %v, want ErrNodeInterrupted", err)
	}
	var nre *NodeRunError
	if !errors.As(err, &nre) {
		t.Fatalf("err is not *NodeRunError: %v", err)
	}
	if nre.ChildPath != "wf/asker@1" {
		t.Errorf("ChildPath = %q, want %q", nre.ChildPath, "wf/asker@1")
	}
	if len(forwarded) != 1 || forwarded[0].RequestedInput == nil {
		t.Errorf("forwarded events = %+v, want 1 RequestedInput event", forwarded)
	}
}

func TestSubScheduler_RunNode_ErrorWinsOverInterrupt(t *testing.T) {
	child := newInterruptThenFailNode("flaky")
	sub := newDynamicSubScheduler(newTopLevelCtx(t), "wf", noopEmit)

	_, err := sub.RunNode(child, nil, runNodeOptions{})
	if !errors.Is(err, ErrNodeFailed) {
		t.Errorf("err = %v, want ErrNodeFailed", err)
	}
	if errors.Is(err, ErrNodeInterrupted) {
		t.Errorf("err = %v; ErrNodeInterrupted must not leak when child fails after RequestInput", err)
	}
}

// TestSubScheduler_RehydrateCache_InvocationScope verifies that
// rehydrateCache serves a child's output from cache only when the
// terminal event belongs to the current invocation. Auto-counter
// run-ids reset to 1 on every fresh activation, so a later user turn
// reuses the same childPath ("wf/child@1"); without the invocation
// filter the prior turn's output would be replayed and the child would
// never re-run — the regression behind the empty second turn of the
// dynamic workflow example. The current-invocation case must still hit
// to preserve within-invocation resume/dedup.
//
// MockInvocationContext.InvocationID() is "test-invocation-id".
func TestSubScheduler_RehydrateCache_InvocationScope(t *testing.T) {
	const childPath = "wf/child@1"
	event := func(invocationID, output string) *session.Event {
		return &session.Event{
			InvocationID: invocationID,
			Output:       output,
			NodeInfo:     &session.NodeInfo{Path: childPath},
		}
	}

	tests := []struct {
		name      string
		events    sliceEvents
		wantHit   bool
		wantValue any
	}{
		{
			name:    "other invocation ignored",
			events:  sliceEvents{event("prev-invocation", "stale")},
			wantHit: false,
		},
		{
			name:      "current invocation wins over prior",
			events:    sliceEvents{event("prev-invocation", "stale"), event("test-invocation-id", "fresh")},
			wantHit:   true,
			wantValue: "fresh",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newMockCtx(t)
			ctx.sess = &eventsSession{events: tc.events}
			sub := newDynamicSubScheduler(agent.NewContext(ctx), "wf", noopEmit).(*dynamicSubScheduler)

			res, ok := sub.awaitOrLead(childPath)
			if ok != tc.wantHit {
				t.Fatalf("awaitOrLead(%q) hit = %v, want %v (res=%+v)", childPath, ok, tc.wantHit, res)
			}
			if ok && res.out != tc.wantValue {
				t.Errorf("cached output = %v, want %v", res.out, tc.wantValue)
			}
		})
	}
}

// =============================================================================
// Test fixtures and helpers
// =============================================================================

func noopEmit(*session.Event) error { return nil }

func TestSubScheduler_RehydrateCache_LatestOutcome(t *testing.T) {
	const path = "parent/child@1"
	output := func() *session.Event {
		return &session.Event{Output: "result", NodeInfo: &session.NodeInfo{Path: path}}
	}
	failure := func() *session.Event {
		ev := &session.Event{NodeInfo: &session.NodeInfo{Path: path}}
		ev.ErrorCode = workflowNodeFailureCode
		return ev
	}
	parentFailure := &session.Event{NodeInfo: &session.NodeInfo{Path: "parent"}}
	parentFailure.CustomMetadata = map[string]any{workflowFailedChildPathsKey: []any{path}}
	resultWithCode := output()
	resultWithCode.ErrorCode = "finish_reason"
	parentCancelled := &session.Event{NodeInfo: &session.NodeInfo{Path: "parent"}}
	parentCancelled.ErrorCode = workflowNodeCancelledCode
	messageOutput := modelEvent(path, "result", true)
	for _, tc := range []struct {
		name    string
		events  sliceEvents
		wantHit bool
	}{
		{name: "failure_after_output", events: sliceEvents{output(), failure()}},
		{name: "later_result", events: sliceEvents{failure(), output()}, wantHit: true},
		{name: "result_with_error_code", events: sliceEvents{resultWithCode}, wantHit: true},
		{name: "message_output", events: sliceEvents{messageOutput}, wantHit: true},
		{name: "parent_recorded_child_failure", events: sliceEvents{output(), parentFailure}},
		{name: "parent_cancelled_without_child_path", events: sliceEvents{output(), parentCancelled}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, ev := range tc.events {
				ev.InvocationID = "test-invocation-id"
			}
			ctx := newMockCtx(t)
			ctx.sess = &eventsSession{events: tc.events}
			sub := newDynamicSubScheduler(agent.Promote(ctx), "parent", noopEmit).(*dynamicSubScheduler)
			_, hit := sub.awaitOrLead(path)
			if hit != tc.wantHit {
				t.Fatal("cache did not reflect the child's latest outcome")
			}
		})
	}
}

func TestSubScheduler_RehydrateCache_ChildFailureMarker(t *testing.T) {
	var attempts int
	child := NewDynamicNode("child", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		attempts++
		if attempts > 1 {
			return "retried", nil
		}
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = "partial"
		if err := emit(ev); err != nil {
			return nil, err
		}
		return nil, errors.New("scripted failure")
	}, NodeConfig{})
	ctx := newMockCtx(t)
	var history sliceEvents
	emit := func(ev *session.Event) error { history = append(history, ev); return nil }
	first := newDynamicSubScheduler(agent.Promote(ctx), "parent", emit).(*dynamicSubScheduler)
	if _, err := first.runNode(child, nil, runNodeOptions{}); !errors.Is(err, ErrNodeFailed) {
		t.Fatal("fixture did not fail after emitting output")
	}
	ctx.sess = &eventsSession{events: history}
	second := newDynamicSubScheduler(agent.Promote(ctx), "parent", noopEmit).(*dynamicSubScheduler)
	out, err := second.runNode(child, nil, runNodeOptions{})
	if err != nil || out != "retried" || attempts != 2 {
		t.Fatal("failed dynamic child was replayed from its partial output")
	}
}

// eventsSession is a minimal session.Session exposing a fixed event
// history; only Events() is consulted by rehydrateCache.
type eventsSession struct {
	events session.Events
}

func (s *eventsSession) ID() string                { return "test-session" }
func (s *eventsSession) AppName() string           { return "test-app" }
func (s *eventsSession) UserID() string            { return "test-user" }
func (s *eventsSession) State() session.State      { return nil }
func (s *eventsSession) Events() session.Events    { return s.events }
func (s *eventsSession) LastUpdateTime() time.Time { return time.Time{} }

func newTopLevelCtx(t *testing.T) agent.Context {
	t.Helper()
	return agent.NewContext(newMockCtx(t))
}

// stubNode emits one Event{Output: out} and exits.
type stubNode struct {
	BaseNode
	out        any
	lastPath   string
	lastBranch string
	lastScope  string
}

func newStubNode(name string, out any) *stubNode {
	return &stubNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{}),
		out:      out,
	}
}

func (n *stubNode) Run(ctx agent.Context, _ any) iter.Seq2[*session.Event, error] {
	n.lastPath = ctx.Path()
	n.lastBranch = ctx.Branch()
	n.lastScope = ctx.IsolationScope()
	out := n.out
	return func(yield func(*session.Event, error) bool) {
		yield(&session.Event{Output: out}, nil)
	}
}

// newSchemaStubNode returns a stubNode carrying an output schema so the
// dynamic sub-scheduler invokes ValidateOutput on its yielded output.
func newSchemaStubNode(name string, schema *jsonschema.Resolved, out any) *stubNode {
	return &stubNode{
		BaseNode: NewBaseNodeWithSchemas(name, "", NodeConfig{}, nil, schema),
		out:      out,
	}
}

func TestSubScheduler_RunNode_ValidatesOutput(t *testing.T) {
	schema := resolveTestSchema[testSchemaInput](t)

	t.Run("valid_passes", func(t *testing.T) {
		child := newSchemaStubNode("ok", schema, map[string]any{"value": "hi"})
		sub := newDynamicSubScheduler(newTopLevelCtx(t), "wf", noopEmit)

		out, err := sub.RunNode(child, nil, runNodeOptions{})
		if err != nil {
			t.Fatalf("runNode: %v", err)
		}
		gotMap, ok := out.(map[string]any)
		if !ok || gotMap["value"] != "hi" {
			t.Errorf("output = %v, want map value=hi", out)
		}
	})

	t.Run("invalid_fails", func(t *testing.T) {
		child := newSchemaStubNode("bad", schema, map[string]any{"value": 123})
		sub := newDynamicSubScheduler(newTopLevelCtx(t), "wf", noopEmit)

		_, err := sub.RunNode(child, nil, runNodeOptions{})
		if !errors.Is(err, ErrNodeFailed) {
			t.Fatalf("err = %v, want ErrNodeFailed", err)
		}
		if !strings.Contains(err.Error(), "output validation failed") {
			t.Errorf("err = %q, want substring %q", err.Error(), "output validation failed")
		}
	})
}

// messageAsOutputNode emits a final model-text event whose content IS
// its output (NodeInfo.MessageAsOutput set, Event.Output nil), like an
// LlmAgent node in single_turn mode.
type messageAsOutputNode struct {
	BaseNode
	text string
}

func newMessageAsOutputNode(name, text string) *messageAsOutputNode {
	return &messageAsOutputNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{}),
		text:     text,
	}
}

func (n *messageAsOutputNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] {
	text := n.text
	return func(yield func(*session.Event, error) bool) {
		ev := &session.Event{NodeInfo: &session.NodeInfo{MessageAsOutput: true}}
		ev.LLMResponse.Content = &genai.Content{
			Role:  "model",
			Parts: []*genai.Part{{Text: text}},
		}
		yield(ev, nil)
	}
}

// requestInputNode emits one RequestedInput event and exits cleanly.
type requestInputNode struct {
	BaseNode
	message string
}

func newRequestInputNode(name, msg string) *requestInputNode {
	return &requestInputNode{
		BaseNode: NewBaseNode(name, "", NodeConfig{}),
		message:  msg,
	}
}

func (n *requestInputNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		yield(&session.Event{
			RequestedInput: &session.RequestInput{
				InterruptID: "iid-1",
				Message:     n.message,
			},
		}, nil)
	}
}

// interruptThenFailNode yields RequestedInput, then yields an error.
type interruptThenFailNode struct{ BaseNode }

func newInterruptThenFailNode(name string) *interruptThenFailNode {
	return &interruptThenFailNode{BaseNode: NewBaseNode(name, "", NodeConfig{})}
}

func (n *interruptThenFailNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		if !yield(&session.Event{
			RequestedInput: &session.RequestInput{InterruptID: "iid", Message: "ask"},
		}, nil) {
			return
		}
		yield(nil, errors.New("boom"))
	}
}

// errYieldNode yields a fixed error as its run error.
type errYieldNode struct {
	BaseNode
	err error
}

func newErrYieldNode(name string, err error) *errYieldNode {
	return &errYieldNode{BaseNode: NewBaseNode(name, "", NodeConfig{}), err: err}
}

func (n *errYieldNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] {
	err := n.err
	return func(yield func(*session.Event, error) bool) {
		yield(nil, err)
	}
}

// TestSubScheduler_RunNode_SpanStatusOnChildError asserts a delegated
// child's invoke_node span is marked Error on a genuine failure but not
// on parent cancellation.
func TestSubScheduler_RunNode_SpanStatusOnChildError(t *testing.T) {
	tests := []struct {
		name       string
		childErr   error
		wantStatus codes.Code
	}{
		{
			name:       "genuine_failure_marks_error",
			childErr:   errors.New("boom"),
			wantStatus: codes.Error,
		},
		{
			name:       "parent_cancellation_not_marked_error",
			childErr:   context.Canceled,
			wantStatus: codes.Unset,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spanExp := tracetest.NewInMemoryExporter()
			telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spanExp)))

			child := newErrYieldNode("c", tc.childErr)
			sub := newDynamicSubScheduler(newTopLevelCtx(t), "wf", noopEmit)

			if _, err := sub.RunNode(child, nil, runNodeOptions{}); err == nil {
				t.Fatal("RunNode: got nil error, want non-nil")
			}

			spans := spanExp.GetSpans()
			if len(spans) != 1 {
				t.Fatalf("got %d spans, want 1", len(spans))
			}
			got := spans[0]
			if got.Name != "invoke_node c" {
				t.Errorf("span name = %q, want %q", got.Name, "invoke_node c")
			}
			if got.Status.Code != tc.wantStatus {
				t.Errorf("span status = %v, want %v", got.Status.Code, tc.wantStatus)
			}
		})
	}
}

type countingEvents struct {
	sliceEvents
	allCalls atomic.Int32
	onFirst  func()
}

func (e *countingEvents) All() iter.Seq[*session.Event] {
	if e.allCalls.Add(1) == 1 && e.onFirst != nil {
		e.onFirst()
	}
	return e.sliceEvents.All()
}

func newReplayContext(t *testing.T, paths ...string) (agent.Context, *countingEvents) {
	t.Helper()
	ctx := newSeededMockCtx(t)
	history := &countingEvents{}
	for _, path := range paths {
		history.sliceEvents = append(history.sliceEvents, &session.Event{
			InvocationID: ctx.InvocationID(), NodeInfo: &session.NodeInfo{Path: path}, Output: "cached",
		})
	}
	ctx.sess = &eventsSession{events: history}
	return agent.NewContext(ctx), history
}

func (e *countingEvents) checkCalls(t *testing.T, want int32) {
	t.Helper()
	if got := e.allCalls.Load(); got != want {
		t.Fatalf("All calls = %d, want %d", got, want)
	}
}

func TestSubScheduler_RehydrateCache_LazyAndOnce(t *testing.T) {
	const path = "parent/child@1"
	ctx, history := newReplayContext(t, path)
	sub := newDynamicSubScheduler(ctx, "parent", noopEmit).(*dynamicSubScheduler)
	history.checkCalls(t, 0)
	partial := session.NewEvent(ctx, ctx.InvocationID())
	partial.Partial, partial.ErrorCode = true, "transient"
	for _, ev := range []*session.Event{
		nil, partial,
		{NodeInfo: &session.NodeInfo{Path: "parent"}},
		{NodeInfo: &session.NodeInfo{Path: "otherX/child@1"}},
		{NodeInfo: &session.NodeInfo{Path: "parent2/child@1"}},
	} {
		sub.rehydrateBeforeEmit(ev)
		history.checkCalls(t, 0)
	}
	for range 2 {
		if result, hit := sub.awaitOrLead(path); !hit || result.out != "cached" {
			t.Fatal("expected cached child result")
		}
		history.checkCalls(t, 1)
	}
}

func TestSubScheduler_RehydrateCache_ConcurrentFirstCallers(t *testing.T) {
	paths := []string{"parent/a@1", "parent/b@1"}
	ctx, history := newReplayContext(t, paths...)
	sub := newDynamicSubScheduler(ctx, "parent", noopEmit).(*dynamicSubScheduler)
	history.checkCalls(t, 0)
	entered, release := make(chan struct{}), make(chan struct{})
	unblock := sync.OnceFunc(func() { close(release) })
	defer unblock()
	history.onFirst = func() {
		close(entered)
		select {
		case <-release:
		case <-time.After(5 * time.Second):
			t.Error("timed out waiting to release history scan")
		}
	}
	var wg sync.WaitGroup
	for i := range 16 {
		wg.Go(func() {
			if result, hit := sub.awaitOrLead(paths[i%2]); !hit || result.out != "cached" {
				t.Error("concurrent caller missed cached result")
			}
		})
	}
	select {
	case <-entered:
	case <-time.After(5 * time.Second):
		t.Fatal("history scan did not start")
	}
	unblock()
	wg.Wait()
	history.checkCalls(t, 1)
}

func TestDynamicNode_RehydrateCache_PreChildEmitFreeze(t *testing.T) {
	const parentPath = "root@1/p@1"
	for _, tc := range []struct {
		name    string
		prepare func(*session.Event, string)
	}{
		{"error_code_nil_node_info", func(ev *session.Event, _ string) { ev.ErrorCode = "transient" }},
		{"node_outcome_metadata", func(ev *session.Event, _ string) {
			ev.CustomMetadata = map[string]any{workflowNodeOutcomeKey: workflowNodeFailureOutcome}
		}},
		{"failed_child_paths_metadata", func(ev *session.Event, path string) {
			ev.CustomMetadata = map[string]any{workflowFailedChildPathsKey: []any{path}}
		}},
		{"explicit_child_path_output", func(ev *session.Event, path string) {
			ev.NodeInfo = &session.NodeInfo{Path: path}
			ev.Output = "emitted"
		}},
		{"ordinary_no_child", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, history := newReplayContext(t)
			var charge atomic.Int32
			child := NewFunctionNode("child", func(agent.Context, any) (string, error) {
				charge.Add(1)
				return "charged", nil
			}, NodeConfig{})
			var replay bool
			parent := NewDynamicNode("p", func(ctx agent.Context, in any, emit func(*session.Event) error) (string, error) {
				if ctx.Path() != parentPath {
					return "", errors.New("unexpected parent path")
				}
				childPath := ctx.Path() + "/child@1"
				if replay {
					ev := session.NewEvent(ctx, ctx.InvocationID())
					if tc.prepare == nil {
						return "ordinary", emit(ev)
					}
					tc.prepare(ev, childPath)
					if err := emit(ev); err != nil {
						return "", err
					}
				}
				return RunNode[string](ctx, child, in)
			}, NodeConfig{})
			wf, err := New("root", []Edge{{From: Start, To: parent}})
			if err != nil {
				t.Fatal("workflow construction failed")
			}
			run := func(want string) {
				t.Helper()
				completed := false
				for ev, err := range wf.Run(ctx) {
					if err != nil {
						t.Fatal("workflow failed")
					}
					// Persist stamped events before the iterator resumes and unblocks emit,
					// just as the runner does before the next RunNode call.
					if !ev.Partial {
						history.sliceEvents = append(history.sliceEvents, ev)
					}
					if ev.NodeInfo != nil && ev.NodeInfo.Path == parentPath && ev.Output == want {
						completed = true
					}
				}
				if !completed {
					t.Fatal("missing expected parent result")
				}
			}
			if tc.prepare != nil {
				run("charged")
				history.allCalls.Store(0)
			}
			replay = true
			if tc.prepare == nil {
				run("ordinary")
				history.checkCalls(t, 0)
				return
			}
			run("charged")
			history.checkCalls(t, 1)
			if got := charge.Load(); got != 1 {
				t.Fatalf("charge calls = %d, want 1", got)
			}
		})
	}
}

func TestSubScheduler_RehydrateCache_NestedStaysEager(t *testing.T) {
	t.Run("subscheduler_only", func(t *testing.T) {
		ctx, history := newReplayContext(t)
		outer := newDynamicSubScheduler(ctx, "outer", noopEmit)
		ctx = ctx.WithDelta(&agent.CommonContextDelta{SubScheduler: &outer})
		sub := newDynamicSubScheduler(ctx, "inner", noopEmit).(*dynamicSubScheduler)
		history.checkCalls(t, 1)
		sub.awaitOrLead("inner/child@1")
		history.checkCalls(t, 1)
	})
	leaf := NewDynamicNode("leaf", func(agent.Context, any, func(*session.Event) error) (string, error) {
		return "done", nil
	}, NodeConfig{})
	edges := []Edge{{From: Start, To: leaf}}
	t.Run("direct_subworkflow_via_orchestrator_ctx", func(t *testing.T) {
		ctx, history := newReplayContext(t)
		inner, err := New("inner", edges)
		if err != nil {
			t.Fatal("inner workflow construction failed")
		}
		outer := NewDynamicNode("outer", func(ctx agent.Context, _ any, _ func(*session.Event) error) (any, error) {
			for _, err := range inner.Run(ctx) {
				if err != nil {
					return nil, err
				}
			}
			return nil, nil
		}, NodeConfig{})
		for _, err := range outer.Run(ctx, nil) {
			if err != nil {
				t.Fatal("outer node failed")
			}
		}
		history.checkCalls(t, 1)
	})
	t.Run("run_node_workflow_node_stays_eager", func(t *testing.T) {
		ctx, history := newReplayContext(t)
		inner, err := NewWorkflowNode("inner", edges)
		if err != nil {
			t.Fatal("workflow node construction failed")
		}
		outer := NewDynamicNode("outer", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
			return RunNode[any](ctx, inner, in)
		}, NodeConfig{})
		for _, err := range outer.Run(ctx, nil) {
			if err != nil {
				t.Fatal("outer node failed")
			}
		}
		history.checkCalls(t, 2)
	})
	t.Run("static_workflow_node_stays_lazy", func(t *testing.T) {
		ctx, history := newReplayContext(t)
		inner, err := NewWorkflowNode("inner", edges)
		if err != nil {
			t.Fatal("workflow node construction failed")
		}
		wf := mustNew(t, []Edge{{From: Start, To: inner}})
		for _, err := range wf.Run(ctx) {
			if err != nil {
				t.Fatal("static workflow failed")
			}
		}
		history.checkCalls(t, 0)
	})
	for _, tc := range []struct {
		name       string
		items      int
		inWorkflow bool
		want       int32
	}{
		{"parallel_worker_shared_path", 2, true, 2},
		{"parallel_worker_single_item", 1, true, 0},
		{"parallel_worker_standalone", 2, false, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, history := newReplayContext(t)
			worker, err := NewParallelWorker("worker", leaf, 0, NodeConfig{})
			if err != nil {
				t.Fatal("worker construction failed")
			}
			input := make([]int, tc.items)
			run := worker.Run(ctx, input)
			if tc.inWorkflow {
				wf := mustNew(t, []Edge{{From: Start, To: worker}})
				run = wf.RunNode(ctx, input)
			}
			for _, err := range run {
				if err != nil {
					t.Fatal("worker failed")
				}
			}
			history.checkCalls(t, tc.want)
		})
	}
	t.Run("root_wrapper_stays_lazy", func(t *testing.T) {
		ctx, history := newReplayContext(t)
		wf, err := New("root", edges, WithRootWrapper())
		if err != nil {
			t.Fatal("root wrapper workflow construction failed")
		}
		for _, err := range wf.Run(ctx) {
			if err != nil {
				t.Fatal("root wrapper workflow failed")
			}
		}
		history.checkCalls(t, 0)
	})
	for _, tc := range []struct {
		name string
		has  bool
		want int32
	}{
		{"plugin_without_on_event_stays_lazy", false, 0},
		{"plugin_with_on_event_is_eager", true, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, history := newReplayContext(t)
			ctx = ctx.WithAgentContext(context.WithValue(ctx, plugincontext.PluginManagerCtxKey, stubOnEventChecker(tc.has)))
			newDynamicSubScheduler(ctx, "parent", noopEmit)
			history.checkCalls(t, tc.want)
		})
	}
}

type stubOnEventChecker bool

func (s stubOnEventChecker) HasOnEventCallback() bool { return bool(s) }

func TestDynamicNode_EndInvocationPropagates(t *testing.T) {
	t.Run("run_node_skips_agent", func(t *testing.T) {
		var agentCalls atomic.Int32
		customAgent, err := agent.New(agent.Config{
			Name: "custom",
			Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					agentCalls.Add(1)
				}
			},
		})
		if err != nil {
			t.Fatal("agent construction failed")
		}
		agentNode, err := NewAgentNode(customAgent, NodeConfig{})
		if err != nil {
			t.Fatal("agent node construction failed")
		}
		p := NewDynamicNode("p", func(ctx agent.Context, _ any, _ func(*session.Event) error) (any, error) {
			ctx.EndInvocation()
			return RunNode[any](ctx, agentNode, nil)
		}, NodeConfig{})
		wf := mustNew(t, []Edge{{From: Start, To: p}})
		ictx := internalcontext.NewInvocationContext(t.Context(), internalcontext.InvocationContextParams{})
		for _, err := range wf.Run(ictx) {
			if err != nil {
				t.Fatal("workflow failed")
			}
		}
		if got := agentCalls.Load(); got != 0 {
			t.Fatalf("agent calls = %d, want 0 after EndInvocation", got)
		}
	})
	t.Run("direct_standalone_ends_caller", func(t *testing.T) {
		ictx := internalcontext.NewInvocationContext(t.Context(), internalcontext.InvocationContextParams{})
		node := NewDynamicNode("end", func(ctx agent.Context, _ any, _ func(*session.Event) error) (any, error) {
			ctx.EndInvocation()
			return nil, nil
		}, NodeConfig{})
		for _, err := range node.Run(agent.Promote(ictx), nil) {
			if err != nil {
				t.Fatal("dynamic node failed")
			}
		}
		if !ictx.Ended() {
			t.Fatal("underlying invocation did not end")
		}
	})
}

func BenchmarkDynamicNode_NoRunNode_LongSession(b *testing.B) {
	node := NewDynamicNode("agent", func(agent.Context, any, func(*session.Event) error) (any, error) {
		return nil, nil
	}, NodeConfig{})
	for _, n := range []int{1000, 10000} {
		b.Run("events="+strconv.Itoa(n), func(b *testing.B) {
			history := make(sliceEvents, n)
			for i := range history {
				history[i] = &session.Event{InvocationID: "prior-invocation"}
			}
			// Use context.Background so WithAgentCancel inside DynamicNode.Run
			// does not accumulate child cancelers on b.Context across iterations.
			ctx := agent.NewContext(&MockInvocationContext{
				Context: context.Background(),
				sess:    &eventsSession{events: history},
			})
			b.ReportAllocs()
			for b.Loop() {
				for _, err := range node.Run(ctx, nil) {
					if err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}
