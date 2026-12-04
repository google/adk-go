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
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// nodeError is an error event with code and message, emitted on branch by the node at path.
func nodeError(path, branch, code, msg string) *session.Event {
	ev := &session.Event{Author: "test", Branch: branch, NodeInfo: &session.NodeInfo{Path: path}}
	ev.ErrorCode, ev.ErrorMessage = code, msg
	return ev
}

// nodeEvent is an event holding parts, emitted on branch by the node at path.
func nodeEvent(path, branch string, parts ...*genai.Part) *session.Event {
	return &session.Event{Author: "test", Branch: branch, NodeInfo: &session.NodeInfo{Path: path}, LLMResponse: modelResponseFromParts(parts...)}
}

// nodeText is an event holding one text part, emitted on branch by the node at path.
func nodeText(path, branch, text string) *session.Event {
	return nodeEvent(path, branch, genai.NewPartFromText(text))
}

// artifactContents returns the parts of every artifact update among events, in order: a text part as its text,
// a raw part as "raw", a URL part as "url" and a data part as "data".
func artifactContents(events []a2a.Event) []string {
	var out []string
	for _, update := range artifactUpdates(events) {
		for _, part := range update.Artifact.Parts {
			switch v := part.Content.(type) {
			case a2a.Text:
				out = append(out, string(v))
			case a2a.Raw:
				out = append(out, "raw")
			case a2a.URL:
				out = append(out, "url")
			default:
				out = append(out, "data")
			}
		}
	}
	return out
}

// statusAt returns events[i] as a status update, failing the test when it is missing or of another kind.
func statusAt(t *testing.T, events []a2a.Event, i int) *a2a.TaskStatusUpdateEvent {
	t.Helper()
	if i >= len(events) {
		t.Fatalf("Execute() yielded %d events, want a status update at index %d", len(events), i)
	}
	status, ok := events[i].(*a2a.TaskStatusUpdateEvent)
	if !ok {
		t.Fatalf("event %d = %T, want *a2a.TaskStatusUpdateEvent", i, events[i])
	}
	return status
}

// outcome is what a test checks of one execution: the final state, the texts of the final status message, and
// the parts of every artifact update as artifactContents lists them.
type outcome struct {
	state     a2a.TaskState
	texts     []string
	artifacts []string
}

// executeEvents runs an executor built from cfg on a runner that yields events, and returns what Execute yielded
// and its final status update. It fails the test when Execute yields an error.
func executeEvents(t *testing.T, cfg ExecutorConfig, events []*session.Event) (executeResult, *a2a.TaskStatusUpdateEvent) {
	t.Helper()
	cfg.RunnerProvider = newScriptedRun(events...).provider()
	res := collect(t.Context(), NewExecutor(cfg), newHookRequest())
	if len(res.errs) != 0 {
		t.Fatalf("Execute() errors = %v, want none", res.errs)
	}
	return res, lastStatus(t, res.events)
}

// checkOutcome runs events as executeEvents does and compares the execution with want.
func checkOutcome(t *testing.T, cfg ExecutorConfig, events []*session.Event, want outcome) {
	t.Helper()
	res, final := executeEvents(t, cfg, events)
	if final.Status.State != want.state {
		t.Errorf("final state = %v, want %v (events %v)", final.Status.State, want.state, describe(res.events))
	}
	if diff := cmp.Diff(want.texts, textsOf(final.Status.Message)); diff != "" {
		t.Errorf("final message texts mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(want.artifacts, artifactContents(res.events)); diff != "" {
		t.Errorf("artifact parts mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a branch is in scope when either branch is empty; the scope prefix lacks the "." separator; the
// error's branch and the result's branch swap roles; the empty branch stops enclosing every branch; a result
// recovers an error emitted after it.
func TestExecute_ErrorRecoveryByBranchScope(t *testing.T) {
	branchError := func(branch string) *session.Event {
		return nodeError("root@1/child@1", branch, "INTERNAL", "branch failed")
	}
	result := func(branch string) *session.Event { return nodeText("root@1/ok@1", branch, "ok") }
	completed := outcome{state: a2a.TaskStateCompleted, artifacts: []string{"ok"}}
	testCases := []struct {
		name   string
		events []*session.Event
		legacy outcome
		new    outcome
	}{
		{
			name:   "same non-empty branch",
			events: []*session.Event{branchError("a.b"), result("a.b")},
			legacy: completed,
			new:    completed,
		},
		{
			name:   "enclosing non-empty branch",
			events: []*session.Event{branchError("a.b.c"), result("a.b")},
			legacy: completed,
			new:    completed,
		},
		{
			name:   "empty branch encloses nested branch",
			events: []*session.Event{branchError("a.b"), result("")},
			legacy: completed,
			new:    completed,
		},
		{
			name:   "sibling branch does not recover",
			events: []*session.Event{branchError("par.bad"), result("par.good")},
			legacy: outcome{state: a2a.TaskStateFailed, texts: []string{"branch failed"}},
			new:    outcome{state: a2a.TaskStateFailed, texts: []string{"branch failed"}, artifacts: []string{"ok"}},
		},
		{
			name:   "descendant branch does not recover ancestor error",
			events: []*session.Event{branchError("a"), result("a.b")},
			legacy: outcome{state: a2a.TaskStateFailed, texts: []string{"branch failed"}},
			new:    outcome{state: a2a.TaskStateFailed, texts: []string{"branch failed"}, artifacts: []string{"ok"}},
		},
		{
			name:   "empty error branch not recovered by non-empty branch",
			events: []*session.Event{branchError(""), result("a")},
			legacy: outcome{state: a2a.TaskStateFailed, texts: []string{"branch failed"}},
			new:    outcome{state: a2a.TaskStateFailed, texts: []string{"branch failed"}, artifacts: []string{"ok"}},
		},
		{
			name:   "prefix without dot separator does not recover",
			events: []*session.Event{branchError("ab"), result("a")},
			legacy: outcome{state: a2a.TaskStateFailed, texts: []string{"branch failed"}},
			new:    outcome{state: a2a.TaskStateFailed, texts: []string{"branch failed"}, artifacts: []string{"ok"}},
		},
		{
			name:   "result before error does not recover",
			events: []*session.Event{result("a"), branchError("a")},
			legacy: outcome{state: a2a.TaskStateFailed, texts: []string{"branch failed"}},
			new:    outcome{state: a2a.TaskStateFailed, texts: []string{"branch failed"}, artifacts: []string{"ok"}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name+" on legacy stream", func(t *testing.T) {
			checkOutcome(t, ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy}, tc.events, tc.legacy)
		})
		t.Run(tc.name+" on new stream", func(t *testing.T) {
			checkOutcome(t, ExecutorConfig{ExposeErrorDetails: true, Stream: StreamNew}, tc.events, tc.new)
		})
	}
}

// Fails if: only a nil NodeInfo makes a root event; an empty node path makes a nested event; a result recovers
// a root error.
func TestExecute_RootErrorNeverRecovered(t *testing.T) {
	recovery := nodeText("root@1", "", "recovered")
	rootError := func(info *session.NodeInfo, msg string) *session.Event {
		ev := &session.Event{Author: "test", NodeInfo: info}
		ev.ErrorCode, ev.ErrorMessage = "E1", msg
		return ev
	}
	testCases := []struct {
		name      string
		events    []*session.Event
		wantTexts []string
	}{
		{
			name:      "nil NodeInfo",
			events:    []*session.Event{rootError(nil, "nil info"), recovery},
			wantTexts: []string{"nil info"},
		},
		{
			name:      "empty NodeInfo.Path",
			events:    []*session.Event{rootError(&session.NodeInfo{Path: "", MessageAsOutput: true}, "empty path"), recovery},
			wantTexts: []string{"empty path"},
		},
		{
			name:      "single-segment NodeInfo.Path",
			events:    []*session.Event{rootError(&session.NodeInfo{Path: "root@1"}, "single segment"), recovery},
			wantTexts: []string{"single segment"},
		},
		{
			name: "root error after sub-agent error",
			events: []*session.Event{
				nodeError("root@1/sub@1", "sub", "E1", "sub failed"),
				nodeError("root@1", "", "E2", "root failed"),
				recovery,
			},
			wantTexts: []string{"root failed"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name+" on legacy stream", func(t *testing.T) {
			checkOutcome(t, ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy}, tc.events, outcome{state: a2a.TaskStateFailed, texts: tc.wantTexts})
		})
		t.Run(tc.name+" on new stream", func(t *testing.T) {
			checkOutcome(t, ExecutorConfig{ExposeErrorDetails: true, Stream: StreamNew}, tc.events, outcome{state: a2a.TaskStateFailed, texts: tc.wantTexts, artifacts: []string{"recovered"}})
		})
	}
}

// Fails if: an event authored by the user, a partial event or an error event counts as a result; an event that
// is not a final response counts as one; node output, inline data, file data or non-blank text stops counting as
// a payload; a thought counts as one; text made only of white space and U+001C to U+001F counts as non-blank.
func TestExecute_SuccessfulResultPredicate(t *testing.T) {
	rootEvent := func(parts ...*genai.Part) *session.Event { return nodeEvent("root@1", "", parts...) }
	functionCall := func(name string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{ID: "c1", Name: name}}
	}
	functionResponse := &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "tool"}}
	unrecovered := func(artifacts ...string) outcome {
		return outcome{state: a2a.TaskStateFailed, texts: []string{"sub failed"}, artifacts: artifacts}
	}
	testCases := []struct {
		name   string
		result *session.Event
		legacy outcome
		new    outcome
	}{
		{
			name:   "node output without content",
			result: &session.Event{Author: "test", NodeInfo: &session.NodeInfo{Path: "root@1"}, Output: map[string]any{"ok": true}},
			legacy: outcome{state: a2a.TaskStateCompleted},
			new:    outcome{state: a2a.TaskStateCompleted},
		},
		{
			name:   "inline data part",
			result: rootEvent(&genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{0x89}}}),
			legacy: outcome{state: a2a.TaskStateCompleted, artifacts: []string{"raw"}},
			new:    outcome{state: a2a.TaskStateCompleted, artifacts: []string{"raw"}},
		},
		{
			name:   "file data part",
			result: rootEvent(&genai.Part{FileData: &genai.FileData{MIMEType: "text/plain", FileURI: "https://example.com/a.txt"}}),
			legacy: outcome{state: a2a.TaskStateCompleted, artifacts: []string{"url"}},
			new:    outcome{state: a2a.TaskStateCompleted, artifacts: []string{"url"}},
		},
		{
			name: "long-running call with non-blank text",
			result: &session.Event{
				Author:             "test",
				NodeInfo:           &session.NodeInfo{Path: "root@1"},
				LongRunningToolIDs: []string{"c1"},
				LLMResponse:        modelResponseFromParts(genai.NewPartFromText("Waiting"), functionCall("ask")),
			},
			legacy: outcome{state: a2a.TaskStateInputRequired, texts: []string{"Waiting"}},
			new:    outcome{state: a2a.TaskStateInputRequired, artifacts: []string{"Waiting"}},
		},
		{
			name: "skip_summarization function response with text",
			result: &session.Event{
				Author:      "test",
				NodeInfo:    &session.NodeInfo{Path: "root@1"},
				Actions:     session.EventActions{SkipSummarization: true},
				LLMResponse: modelResponseFromParts(genai.NewPartFromText("done"), functionResponse),
			},
			legacy: outcome{state: a2a.TaskStateCompleted, artifacts: []string{"done", "data"}},
			new:    outcome{state: a2a.TaskStateCompleted, artifacts: []string{"done", "data"}},
		},
		{
			name:   "user author",
			result: &session.Event{Author: "user", NodeInfo: &session.NodeInfo{Path: "root@1"}, LLMResponse: modelResponseFromParts(genai.NewPartFromText("hello"))},
			legacy: unrecovered(),
			new:    unrecovered("hello"),
		},
		{
			name:   "partial event",
			result: &session.Event{Author: "test", NodeInfo: &session.NodeInfo{Path: "root@1"}, LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText("chunk"))},
			legacy: unrecovered(),
			new:    unrecovered("chunk", "data"),
		},
		{
			name: "partial event with skip summarization",
			result: func() *session.Event {
				ev := &session.Event{Author: "test", NodeInfo: &session.NodeInfo{Path: "root@1"}, LLMResponse: modelPartialResponseFromParts(genai.NewPartFromText("chunk"))}
				ev.Actions.SkipSummarization = true
				return ev
			}(),
			legacy: unrecovered(),
			new:    unrecovered("chunk", "data"),
		},
		{
			name: "error event carrying text and output",
			result: &session.Event{
				Author:   "test",
				NodeInfo: &session.NodeInfo{Path: "root@1"},
				Output:   "out",
				LLMResponse: model.LLMResponse{
					Content:      &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{genai.NewPartFromText("ok")}},
					ErrorCode:    "E2",
					ErrorMessage: "sub failed",
				},
			},
			legacy: unrecovered(),
			new:    unrecovered("ok"),
		},
		{
			name:   "thought-only part",
			result: rootEvent(&genai.Part{Text: "thinking", Thought: true}),
			legacy: unrecovered(),
			new:    unrecovered("thinking"),
		},
		{
			name:   "leading thought part before non-blank text",
			result: rootEvent(&genai.Part{Text: "thinking", Thought: true}, genai.NewPartFromText("answer")),
			legacy: outcome{state: a2a.TaskStateCompleted, artifacts: []string{"thinking", "answer"}},
			new:    outcome{state: a2a.TaskStateCompleted, artifacts: []string{"thinking", "answer"}},
		},
		{
			name:   "whitespace and separator-only text",
			result: rootEvent(genai.NewPartFromText(" \t\n\r\u001c\u001d\u001e\u001f\u00a0\u3000")),
			legacy: unrecovered(),
			new:    unrecovered(" \t\n\r\u001c\u001d\u001e\u001f\u00a0\u3000"),
		},
		{
			name:   "state-only event",
			result: &session.Event{Author: "test", NodeInfo: &session.NodeInfo{Path: "root@1"}, Actions: session.EventActions{StateDelta: map[string]any{"k": "v"}}},
			legacy: unrecovered(),
			new:    unrecovered(),
		},
		{
			name:   "plain function call with text",
			result: rootEvent(genai.NewPartFromText("calling"), functionCall("tool")),
			legacy: unrecovered(),
			new:    unrecovered("calling", "data"),
		},
		{
			name: "long-running function call without payload",
			result: &session.Event{
				Author:             "test",
				NodeInfo:           &session.NodeInfo{Path: "root@1"},
				LongRunningToolIDs: []string{"c1"},
				LLMResponse:        modelResponseFromParts(functionCall("ask")),
			},
			legacy: unrecovered(),
			new:    unrecovered(),
		},
		{
			name: "skip_summarization function response without payload",
			result: &session.Event{
				Author:      "test",
				NodeInfo:    &session.NodeInfo{Path: "root@1"},
				Actions:     session.EventActions{SkipSummarization: true},
				LLMResponse: modelResponseFromParts(functionResponse),
			},
			legacy: unrecovered(),
			new:    unrecovered("data"),
		},
		{
			name:   "trailing code execution result with text",
			result: rootEvent(genai.NewPartFromText("code output"), genai.NewPartFromCodeExecutionResult(genai.OutcomeOK, "42")),
			legacy: unrecovered(),
			new:    unrecovered("code output", "data"),
		},
	}
	for _, tc := range testCases {
		events := []*session.Event{nodeError("root@1/sub@1", "sub", "INTERNAL", "sub failed"), tc.result}
		t.Run(tc.name+" on legacy stream", func(t *testing.T) {
			checkOutcome(t, ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy}, events, tc.legacy)
		})
		t.Run(tc.name+" on new stream", func(t *testing.T) {
			checkOutcome(t, ExecutorConfig{ExposeErrorDetails: true, Stream: StreamNew}, events, tc.new)
		})
	}
}

// Fails if: the new stream keeps the update of the first error event only, or reports the last unresolved error
// instead of the first; the legacy stream reports the first remaining failure instead of the last; the new stream
// decides recovery for a copy of the event instead of the event the runner yielded.
func TestExecute_UnresolvedErrorSelectionOrder(t *testing.T) {
	recoveredFirst := func() []*session.Event {
		return []*session.Event{
			nodeError("root@1/a@1", "a", "E1", "recovered first"),
			nodeError("root@1/b@1", "b", "E2", "unrecovered second"),
			nodeText("root@1/a@1", "a", "ok"),
		}
	}
	twoUnresolved := []*session.Event{
		nodeError("root@1/a@1", "a", "E1", "recovered first"),
		nodeText("root@1/a@1", "a", "ok"),
		nodeError("root@1/b@1", "b", "E2", "unresolved first"),
		nodeError("root@1/c@1", "c", "E3", "unresolved latest"),
	}
	dropEverything := func(context.Context, a2a.TaskInfo, GenAIPartConverter) (ADKEventConverter, error) {
		return func(context.Context, *session.Event) ([]a2a.Event, error) { return []a2a.Event{}, nil }, nil
	}
	longRunningError := &session.Event{
		Author:             "test",
		LongRunningToolIDs: []string{"c1"},
		LLMResponse: model.LLMResponse{
			Content:      &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "ask"}}}},
			ErrorCode:    "E",
			ErrorMessage: "boom",
		},
	}
	testCases := []struct {
		name            string
		cfg             ExecutorConfig
		events          []*session.Event
		want            outcome
		wantUpdateCode  any // adk_error_code in the final update's metadata
		wantMessageCode any // adk_error_code in the final message's metadata
	}{
		{
			name:            "recovered first error then one unresolved error on legacy stream",
			cfg:             ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy},
			events:          recoveredFirst(),
			want:            outcome{state: a2a.TaskStateFailed, texts: []string{"unrecovered second"}},
			wantMessageCode: "E2",
		},
		{
			name:           "recovered first error then one unresolved error on new stream",
			cfg:            ExecutorConfig{ExposeErrorDetails: true, Stream: StreamNew},
			events:         recoveredFirst(),
			want:           outcome{state: a2a.TaskStateFailed, texts: []string{"unrecovered second"}, artifacts: []string{"ok"}},
			wantUpdateCode: "E2",
		},
		{
			name:            "recovered first error then two unresolved errors on legacy stream",
			cfg:             ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy},
			events:          twoUnresolved,
			want:            outcome{state: a2a.TaskStateFailed, texts: []string{"unresolved latest"}},
			wantMessageCode: "E3",
		},
		{
			name:           "recovered first error then two unresolved errors on new stream",
			cfg:            ExecutorConfig{ExposeErrorDetails: true, Stream: StreamNew},
			events:         twoUnresolved,
			want:           outcome{state: a2a.TaskStateFailed, texts: []string{"unresolved first"}, artifacts: []string{"ok"}},
			wantUpdateCode: "E2",
		},
		{
			name:           "new stream with custom ADKEventConverter records error after first is recovered",
			cfg:            ExecutorConfig{ExposeErrorDetails: true, Stream: StreamNew, ADKEventConverterProvider: dropEverything},
			events:         recoveredFirst(),
			want:           outcome{state: a2a.TaskStateFailed, texts: []string{"unrecovered second"}},
			wantUpdateCode: "E2",
		},
		{
			name:           "error event carrying a long-running call on new stream",
			cfg:            ExecutorConfig{ExposeErrorDetails: true, Stream: StreamNew},
			events:         []*session.Event{longRunningError},
			want:           outcome{state: a2a.TaskStateFailed, texts: []string{"boom"}},
			wantUpdateCode: "E",
		},
		{
			name:           "error event carrying a long-running call on new stream with custom converter",
			cfg:            ExecutorConfig{ExposeErrorDetails: true, Stream: StreamNew, ADKEventConverterProvider: dropEverything},
			events:         []*session.Event{longRunningError},
			want:           outcome{state: a2a.TaskStateFailed, texts: []string{"boom"}},
			wantUpdateCode: "E",
		},
		{
			name:   "message-only error on new stream with custom converter fails task",
			cfg:    ExecutorConfig{ExposeErrorDetails: true, Stream: StreamNew, ADKEventConverterProvider: dropEverything},
			events: []*session.Event{nodeError("root@1/sub@1", "sub", "", "message only")},
			want:   outcome{state: a2a.TaskStateFailed, texts: []string{"message only"}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			res, final := executeEvents(t, tc.cfg, tc.events)

			if final.Status.State != tc.want.state {
				t.Errorf("final state = %v, want %v (events %v)", final.Status.State, tc.want.state, describe(res.events))
			}
			if diff := cmp.Diff(tc.want.texts, textsOf(final.Status.Message)); diff != "" {
				t.Errorf("final message texts mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.want.artifacts, artifactContents(res.events)); diff != "" {
				t.Errorf("artifact parts mismatch (-want +got):\n%s", diff)
			}
			if got := final.Metadata[metadataErrorCodeKey]; got != tc.wantUpdateCode {
				t.Errorf("final update %s = %v, want %v", metadataErrorCodeKey, got, tc.wantUpdateCode)
			}
			if got := final.Status.Message.Metadata[metadataErrorCodeKey]; got != tc.wantMessageCode {
				t.Errorf("final message %s = %v, want %v", metadataErrorCodeKey, got, tc.wantMessageCode)
			}
		})
	}
}

// Fails if: only an error code makes an event count as an error for recovery; a later result does not recover
// an error event that has only an error message.
func TestExecute_ErrorMessageOnlyRecoveryAndStreamDifference(t *testing.T) {
	messageOnly := func() *session.Event { return nodeError("root@1/sub@1", "sub", "", "message only") }
	testCases := []struct {
		name   string
		stream StreamMode
		events []*session.Event
		want   outcome
	}{
		{
			name:   "recovered on new stream",
			stream: StreamNew,
			events: []*session.Event{messageOnly(), nodeText("root@1", "", "answer")},
			want:   outcome{state: a2a.TaskStateCompleted, artifacts: []string{"answer"}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			checkOutcome(t, ExecutorConfig{ExposeErrorDetails: true, Stream: tc.stream}, tc.events, tc.want)
		})
	}
}

// Fails if: a failure stops auth-required or input-required from being recorded; a working update replaces the
// message of a paused result; the new stream skips the failure for long-running calls that converted to no part
// because a recovered error was recorded; the status update published for an error event changes.
func TestExecute_RecoveredErrorPreservesPauseAndDroppedLongRunningError(t *testing.T) {
	t.Run("legacy auth-required before recovered error outranks later input-required and keeps mid-run updates", func(t *testing.T) {
		auth := legacyPauseEvent("auth-msg", "c1", "adk_request_credential")
		auth.Branch = "auth"
		input := legacyPauseEvent("input-msg", "c2", "ask")
		input.Branch = "in"
		events := []*session.Event{auth, nodeError("root@1/sub@1", "sub", "E1", "sub failed"), input, nodeText("root@1", "", "recovered")}

		res, final := executeEvents(t, ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy}, events)

		if final.Status.State != a2a.TaskStateInputRequired {
			t.Errorf("final state = %v, want %v", final.Status.State, a2a.TaskStateInputRequired)
		}
		if diff := cmp.Diff([]string{"auth-msg"}, textsOf(final.Status.Message)); diff != "" {
			t.Errorf("final message texts mismatch (-want +got):\n%s", diff)
		}
		wantEvents := []string{"task:submitted", "status:working", "status:working", "status:working", "status:working", "status:working", "status:input_required"}
		if diff := cmp.Diff(wantEvents, describe(res.events)); diff != "" {
			t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"sub failed"}, textsOf(statusAt(t, res.events, 3).Status.Message)); diff != "" {
			t.Errorf("status update of the error event: message texts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("legacy auth-required after a recovered error is kept", func(t *testing.T) {
		auth := legacyPauseEvent("auth-msg", "c1", "adk_request_credential")
		auth.Branch = "auth"
		events := []*session.Event{nodeError("root@1/sub@1", "sub", "E1", "sub failed"), auth, nodeText("root@1", "", "recovered")}

		checkOutcome(t, ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy}, events, outcome{state: a2a.TaskStateInputRequired, texts: []string{"auth-msg"}})
	})

	t.Run("new stream recovered error falls through to errNoLongRunningParts", func(t *testing.T) {
		dropCalls := func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			if part.FunctionCall != nil {
				return nil, nil
			}
			return []*a2a.Part{a2a.NewTextPart(part.Text)}, nil
		}
		events := []*session.Event{nodeError("root@1/sub@1", "sub", "E1", "sub failed"), longRunningCall("c1", "ask"), nodeText("root@1", "", "recovered")}

		checkOutcome(t, ExecutorConfig{ExposeErrorDetails: true, Stream: StreamNew, GenAIPartConverter: dropCalls}, events, outcome{
			state:     a2a.TaskStateFailed,
			texts:     []string{"Long-running function calls produced no A2A response parts"},
			artifacts: []string{"recovered"},
		})
	})
}

// Fails if: a failed update published for an event that is not an error event is dropped when a later result
// arrives; the result check dereferences a nil part.
func TestExecute_LegacyNonErrorFailureNeverRecoveredAndNilPartSafe(t *testing.T) {
	failedUpdate := func(ctx InterceptorContext, text string) a2a.Event {
		return a2a.NewStatusUpdateEvent(ctx.RequestContext(), a2a.TaskStateFailed, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart(text)))
	}
	failSubBranch := ExecuteInterceptor{AfterEvent: func(ctx InterceptorContext, event a2a.Event, adkEvent *session.Event) ([]a2a.Event, error) {
		if adkEvent.Branch != "sub" {
			return []a2a.Event{event}, nil
		}
		return []a2a.Event{failedUpdate(ctx, "hook failure")}, nil
	}}
	convertSubBranchToFailure := func(ctx InterceptorContext, event *session.Event, conv GenAIPartConverter) ([]a2a.Event, error) {
		if event.Branch != "sub" {
			return LegacyEventToA2AEvents(ctx, event, conv)
		}
		return []a2a.Event{failedUpdate(ctx, "converter failure")}, nil
	}
	childThenRoot := func() []*session.Event {
		return []*session.Event{nodeText("root@1/sub@1", "sub", "child step"), nodeText("root@1", "", "root answer")}
	}
	testCases := []struct {
		name   string
		cfg    ExecutorConfig
		events []*session.Event
		want   outcome
	}{
		{
			name:   "after-event interceptor failure on non-root non-error event survives root recovery",
			cfg:    ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy, ExecuteInterceptors: []ExecuteInterceptor{failSubBranch}},
			events: childThenRoot(),
			want:   outcome{state: a2a.TaskStateFailed, texts: []string{"hook failure"}},
		},
		{
			name:   "custom legacy converter failure on non-root non-error event survives root recovery",
			cfg:    ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy, LegacyEventConverter: convertSubBranchToFailure},
			events: childThenRoot(),
			want:   outcome{state: a2a.TaskStateFailed, texts: []string{"converter failure"}},
		},
		{
			name:   "custom legacy converter failure on message-only error event is recovered by root",
			cfg:    ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy, LegacyEventConverter: convertSubBranchToFailure},
			events: []*session.Event{nodeError("root@1/sub@1", "sub", "", "message only"), nodeText("root@1", "", "answer")},
			want:   outcome{state: a2a.TaskStateCompleted, artifacts: []string{"answer"}},
		},
		{
			name: "event with nil part in Content.Parts fails cleanly after error observation",
			cfg:  ExecutorConfig{ExposeErrorDetails: true, Stream: StreamLegacy},
			events: []*session.Event{
				nodeError("root@1/sub@1", "sub", "E1", "sub failed"),
				nodeEvent("root@1", "", nil),
			},
			want: outcome{state: a2a.TaskStateFailed, texts: []string{"part 0 is nil"}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			checkOutcome(t, tc.cfg, tc.events, tc.want)
		})
	}
}
