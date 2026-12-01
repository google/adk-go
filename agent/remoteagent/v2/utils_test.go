// Copyright 2025 Google LLC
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

package remoteagent

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/plugininternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

func newTestInvocationContext(t *testing.T, agentName string, events ...*session.Event) agent.InvocationContext {
	t.Helper()
	ctx := t.Context()
	store := session.InMemoryService()
	resp, err := store.Create(ctx, &session.CreateRequest{AppName: "test", UserID: "test-user"})
	if err != nil {
		t.Errorf("store.Create() error = %v", err)
		return nil
	}
	for _, event := range events {
		if err := store.AppendEvent(ctx, resp.Session, event); err != nil {
			t.Errorf("store.AppendEvent() error = %v", err)
			return nil
		}
	}
	name := agentName
	if name == "" {
		name = "anonymous"
	}
	a, err := agent.New(agent.Config{Name: name})
	if err != nil {
		t.Errorf("agent.New() error = %v", err)
		return nil
	}
	if agentName == "" {
		a = anonymousAgent{a}
	}
	return icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Agent:   a,
		Session: resp.Session,
	})
}

// anonymousAgent reports an empty name. agent.New rejects one, but a wrapper
// that embeds an agent and overrides Name can still run with it.
type anonymousAgent struct {
	agent.Agent
}

func (anonymousAgent) Name() string { return "" }

// userInputText is a text part as the history path sends it for a
// user-authored event.
func userInputText(text string) *a2a.Part {
	p := a2a.NewTextPart(text)
	p.SetMeta("is_user_input", true)
	return p
}

func newEventFromParts(author string, parts ...*genai.Part) *session.Event {
	var role genai.Role = genai.RoleModel
	if author == "user" {
		role = genai.RoleUser
	}
	event := &session.Event{Author: author, Actions: session.EventActions{StateDelta: map[string]any{}, ArtifactDelta: map[string]int64{}}}
	if len(parts) > 0 {
		event.Content = genai.NewContentFromParts(parts, role)
	}
	return event
}

func TestGetUserFunctionCallAt(t *testing.T) {
	remoteName := "test-agent"
	testCases := []struct {
		name    string
		events  []*session.Event
		atIndex int
		success bool
	}{
		{
			name: "success",
			events: []*session.Event{
				newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "id-1"}}),
				newEventFromParts(genai.RoleUser, &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "id-1"}}),
			},
			atIndex: 1,
			success: true,
		},
		{
			name: "success with event in-between",
			events: []*session.Event{
				newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "id-1"}}),
				newEventFromParts(remoteName, &genai.Part{Text: "another event"}),
				newEventFromParts(genai.RoleUser, &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "id-1"}}),
			},
			atIndex: 2,
			success: true,
		},
		{
			name: "success with multiple parts in-between",
			events: []*session.Event{
				newEventFromParts(remoteName,
					&genai.Part{Text: "calling"},
					&genai.Part{FunctionCall: &genai.FunctionCall{ID: "id-1"}},
					&genai.Part{Text: "called"},
				),
				newEventFromParts(genai.RoleUser,
					&genai.Part{Text: "responding"},
					&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "id-1"}},
					&genai.Part{Text: "responded"},
				),
			},
			atIndex: 1,
			success: true,
		},
		{
			name: "failf if not response index",
			events: []*session.Event{
				newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "id-1"}}),
				newEventFromParts(remoteName, &genai.Part{Text: "another event"}),
				newEventFromParts(genai.RoleUser, &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "id-1"}}),
			},
			atIndex: 1,
			success: false,
		},
		{
			name: "fail if not user author",
			events: []*session.Event{
				newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "id-1"}}),
				newEventFromParts(remoteName, &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "id-1"}}),
			},
			success: false,
		},
		{
			name: "fail if no matching function call",
			events: []*session.Event{
				newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "id-2"}}),
				newEventFromParts(genai.RoleUser, &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "id-1"}}),
			},
			success: false,
		},
		{
			name: "fail if call authored by another agent",
			events: []*session.Event{
				newEventFromParts("coordinator", &genai.Part{FunctionCall: &genai.FunctionCall{ID: "id-1"}}),
				newEventFromParts(genai.RoleUser, &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "id-1"}}),
			},
			atIndex: 1,
			success: false,
		},
		{
			name: "fail if function call ID is empty",
			events: []*session.Event{
				newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "", Name: "peer_tool"}}),
				newEventFromParts(genai.RoleUser, &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "", Name: "peer_tool"}}),
			},
			atIndex: 1,
			success: false,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ictx := newTestInvocationContext(t, remoteName, tc.events...)
			got := getUserFunctionCallAt(ictx.Session().Events(), tc.atIndex, remoteName, "")
			if !tc.success && got != nil {
				t.Errorf("getUserFunctionCallAt() = %v, want nil", got)
			}
			if tc.success && got == nil {
				t.Error("getUserFunctionCallAt() = nil, want non-nil")
			}
		})
	}
}

func TestGetUserFunctionCallAtMixedResponseTasks(t *testing.T) {
	const remoteName = "remote-agent"
	remoteCall := func(id string, taskID a2a.TaskID) *session.Event {
		event := newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: id}})
		event.CustomMetadata = adka2a.ToCustomMetadata(taskID, "remote-context")
		return event
	}
	cachedCall := newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "reused"}})
	cachedCall.CustomMetadata = map[string]any{plugininternal.BeforeRunReplyKey: true}
	for _, tc := range []struct {
		name       string
		events     []*session.Event
		wantTaskID string
	}{
		{
			name: "first matching response keeps task priority",
			events: []*session.Event{
				remoteCall("first", "first-task"),
				remoteCall("second", "second-task"),
				newEventFromParts("user",
					&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "first"}},
					&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "second"}},
				),
			},
			wantTaskID: "first-task",
		},
		{
			name: "cached response does not hide later peer response",
			events: []*session.Event{
				remoteCall("reused", "completed-task"),
				remoteCall("current", "current-task"),
				cachedCall,
				newEventFromParts("user",
					&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "reused"}},
					&genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "current"}},
				),
			},
			wantTaskID: "current-task",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newTestInvocationContext(t, remoteName, tc.events...)
			events := ctx.Session().Events()
			got := getUserFunctionCallAt(events, events.Len()-1, remoteName, "")
			if got == nil {
				t.Fatal("getUserFunctionCallAt() = nil, want a peer response")
			}
			if got.taskID != a2a.TaskID(tc.wantTaskID) || got.contextID != "remote-context" {
				t.Error("mixed responses selected the wrong remote task or context")
			}
		})
	}
}

func TestToMissingRemoteSessionParts(t *testing.T) {
	remoteName := "remote-agent"
	testCases := []struct {
		name          string
		events        []*session.Event
		wantParts     []*a2a.Part
		wantContextID string
	}{
		{
			name: "all message parts collected",
			events: []*session.Event{
				newEventFromParts("user", &genai.Part{Text: "hello"}),
				newEventFromParts("user", &genai.Part{Text: "foo"}, &genai.Part{Text: "bar"}),
			},
			wantParts: []*a2a.Part{
				userInputText("hello"),
				userInputText("foo"),
				userInputText("bar"),
			},
		},
		{
			name: "other agent messages are rephrased",
			events: []*session.Event{
				newEventFromParts("another-agent", &genai.Part{Text: "foo"}),
				newEventFromParts("user", &genai.Part{Text: "bar"}),
			},
			wantParts: []*a2a.Part{
				userInputText("For context:"),
				userInputText("[another-agent] said: foo"),
				userInputText("bar"),
			},
		},
		{
			name: "other agent thoughts are skipped",
			events: []*session.Event{
				newEventFromParts("another-agent", &genai.Part{Text: "foo", Thought: true}),
				newEventFromParts("user", &genai.Part{Text: "bar"}),
			},
			wantParts: []*a2a.Part{
				userInputText("bar"),
			},
		},
		{
			name: "events before the last remote response excluded",
			events: []*session.Event{
				newEventFromParts("user", &genai.Part{Text: "hello"}),
				newEventFromParts(remoteName, &genai.Part{Text: "hi"}),
				newEventFromParts("user", &genai.Part{Text: "foo"}),
				newEventFromParts("user", &genai.Part{Text: "bar"}),
			},
			wantParts: []*a2a.Part{
				userInputText("foo"),
				userInputText("bar"),
			},
		},
		{
			name: "contextID of the last remote agent response returned",
			events: []*session.Event{
				{
					Author: remoteName,
					LLMResponse: model.LLMResponse{
						Content:        genai.NewContentFromParts([]*genai.Part{{Text: "hi"}}, genai.RoleModel),
						CustomMetadata: adka2a.ToCustomMetadata(a2a.NewTaskID(), "ctxID-123"),
					},
				},
			},
			wantParts:     []*a2a.Part{},
			wantContextID: "ctxID-123",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ictx := newTestInvocationContext(t, remoteName, tc.events...)
			gotParts, gotContextID := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})
			if tc.wantContextID != gotContextID {
				t.Errorf("toMissingRemoteSessionParts() contextID = %s, want %s", gotContextID, tc.wantContextID)
			}
			if diff := cmp.Diff(tc.wantParts, gotParts); diff != "" {
				t.Errorf("toMissingRemoteSessionParts() wrong result (+got,-want):\ngot = %v\nwant = %v\ndiff = %v", gotParts, tc.wantParts, diff)
			}
		})
	}
}

func TestPresentAsUserMessage(t *testing.T) {
	testCases := []struct {
		name  string
		input *session.Event
		want  *session.Event
	}{
		{
			name:  "text presented",
			input: newEventFromParts("some agent", genai.NewPartFromText("hello")),
			want: newEventFromParts(
				"user",
				genai.NewPartFromText("For context:"),
				genai.NewPartFromText("[some agent] said: hello"),
			),
		},
		{
			name:  "function call presented",
			input: newEventFromParts("some agent", genai.NewPartFromFunctionCall("get_weather", map[string]any{"city": "Warsaw"})),
			want: newEventFromParts(
				"user",
				genai.NewPartFromText("For context:"),
				genai.NewPartFromText(fmt.Sprintf("[some agent] called tool get_weather with parameters: %v", map[string]any{"city": "Warsaw"})),
			),
		},
		{
			name:  "function call result presented",
			input: newEventFromParts("some agent", genai.NewPartFromFunctionResponse("get_weather", map[string]any{"temp": "1C"})),
			want: newEventFromParts(
				"user",
				genai.NewPartFromText("For context:"),
				genai.NewPartFromText(fmt.Sprintf("[some agent] get_weather tool returned result: %v", map[string]any{"temp": "1C"})),
			),
		},
		{
			name: "other part types unmodified",
			input: newEventFromParts(
				"some agent",
				genai.NewPartFromFile(genai.File{Name: "cat.png"}),
				genai.NewPartFromExecutableCode("print('hello, world!')", genai.LanguagePython),
				genai.NewPartFromCodeExecutionResult(genai.OutcomeOK, "hello, world!"),
			),
			want: newEventFromParts(
				"user",
				genai.NewPartFromText("For context:"),
				genai.NewPartFromFile(genai.File{Name: "cat.png"}),
				genai.NewPartFromExecutableCode("print('hello, world!')", genai.LanguagePython),
				genai.NewPartFromCodeExecutionResult(genai.OutcomeOK, "hello, world!"),
			),
		},
		{
			name:  "thought skipped",
			input: newEventFromParts("some agent", &genai.Part{Text: "hello", Thought: true}),
			want:  newEventFromParts("user"),
		},
		{
			name:  "thought with other parts",
			input: newEventFromParts("some agent", &genai.Part{Text: "thinking...", Thought: true}, genai.NewPartFromText("done")),
			want: newEventFromParts(
				"user",
				genai.NewPartFromText("For context:"),
				genai.NewPartFromText("[some agent] said: done"),
			),
		},
	}
	ignoreFields := []cmp.Option{
		cmpopts.IgnoreFields(session.Event{}, "ID"),
		cmpopts.IgnoreFields(session.Event{}, "InvocationID"),
		cmpopts.IgnoreFields(session.Event{}, "Timestamp"),
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ictx := newTestInvocationContext(t, "test")
			got := presentAsUserMessage(ictx, tc.input)
			if diff := cmp.Diff(tc.want, got, ignoreFields...); diff != "" {
				t.Errorf("presentAsUserMessage() wrong result (+got,-want):\ngot = %+v\nwant = %+v\ndiff = %v", got, tc.want, diff)
			}
		})
	}
}

func TestProbe_UnmatchedFunctionResponseSentRaw(t *testing.T) {
	ctx := t.Context()
	store := session.InMemoryService()
	resp, err := store.Create(ctx, &session.CreateRequest{AppName: "t", UserID: "u"})
	if err != nil {
		t.Fatal(err)
	}

	// A function response answering a call the remote peer never made.
	fr := newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
		ID: "fc-local", Name: "local_tool", Response: map[string]any{"v": 1},
	}})
	// Not the last event, so the getUserFunctionCallAt resume path is not taken.
	tail := newEventFromParts("user", genai.NewPartFromText("and now ask the peer"))
	for _, e := range []*session.Event{fr, tail} {
		if err := store.AppendEvent(ctx, resp.Session, e); err != nil {
			t.Fatal(err)
		}
	}
	a, err := agent.New(agent.Config{Name: "remote-agent"})
	if err != nil {
		t.Fatal(err)
	}
	ictx := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Agent: a, Session: resp.Session,
	})

	msg, err := newMessage(ictx, A2AConfig{})
	if err != nil {
		t.Fatalf("newMessage() error = %v", err)
	}
	if len(msg.Parts) != 2 {
		t.Fatalf("len(msg.Parts) = %d, want 2", len(msg.Parts))
	}

	// Unmatched function response must be rendered as text, not a raw A2A function_response.
	got0 := msg.Parts[0].Text()
	wantPrefix := "Tool local_tool returned:"
	if !strings.HasPrefix(got0, wantPrefix) {
		b, _ := json.Marshal(msg.Parts[0])
		t.Fatalf("part[0] = %s, want text starting with %q", b, wantPrefix)
	}
	if !strings.Contains(got0, `"v":1`) {
		t.Fatalf("part[0] text = %q, want compact JSON payload", got0)
	}
	if meta := msg.Parts[0].Metadata; meta != nil {
		if typ, ok := meta[adka2a.ToA2AMetaKey("type")]; ok && typ == "function_response" {
			t.Fatalf("part[0] still has function_response metadata: %v", meta)
		}
	}
	if got := msg.Parts[1].Text(); got != "and now ask the peer" {
		t.Fatalf("part[1].Text() = %q, want %q", got, "and now ask the peer")
	}
}

func TestToMissingRemoteSessionParts_KeepsMatchedFunctionResponse(t *testing.T) {
	remoteName := "remote-agent"
	events := []*session.Event{
		newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-remote", Name: "peer_tool"}}),
		newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
			ID: "fc-remote", Name: "peer_tool", Response: map[string]any{"ok": true},
		}}),
		newEventFromParts("user", genai.NewPartFromText("continue")),
	}
	// Last remote event is the function call, so missing parts start at the response.
	ictx := newTestInvocationContext(t, remoteName, events...)
	gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})
	if len(gotParts) < 2 {
		t.Fatalf("len(gotParts) = %d, want >= 2", len(gotParts))
	}
	// Matched response should remain a data part with function_response type.
	meta := gotParts[0].Metadata
	if meta == nil || meta[adka2a.ToA2AMetaKey("type")] != "function_response" {
		b, _ := json.Marshal(gotParts[0])
		t.Fatalf("matched function response not preserved as A2A function_response: %s", b)
	}
	if got := gotParts[1].Text(); got != "continue" {
		t.Fatalf("part[1].Text() = %q, want %q", got, "continue")
	}
}

func TestToMissingRemoteSessionParts_CoordinatorCallStillRewritten(t *testing.T) {
	remoteName := "remote-agent"
	// Coordinator authored the matching call ID — author filter must exclude it
	// from remoteFCIDs so the response is still rewritten to text.
	// Place the coordinator call before the last remote event so it stays in
	// session history for collectRemoteFunctionCallIDs but is not re-emitted.
	events := []*session.Event{
		newEventFromParts("coordinator", &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-shared", Name: "local_tool"}}),
		newEventFromParts(remoteName, genai.NewPartFromText("hi")),
		newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
			ID: "fc-shared", Name: "local_tool", Response: map[string]any{"v": 1},
		}}),
		newEventFromParts("user", genai.NewPartFromText("ask peer")),
	}
	ictx := newTestInvocationContext(t, remoteName, events...)
	gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})
	if len(gotParts) < 2 {
		t.Fatalf("len(gotParts) = %d, want >= 2", len(gotParts))
	}
	got0 := gotParts[0].Text()
	wantPrefix := "Tool local_tool returned:"
	if !strings.HasPrefix(got0, wantPrefix) {
		b, _ := json.Marshal(gotParts[0])
		t.Fatalf("part[0] = %s, want text starting with %q (coordinator call must not count as remote)", b, wantPrefix)
	}
	if meta := gotParts[0].Metadata; meta != nil {
		if typ, ok := meta[adka2a.ToA2AMetaKey("type")]; ok && typ == "function_response" {
			t.Fatalf("part[0] still has function_response metadata: %v", meta)
		}
	}
}

func TestToMissingRemoteSessionParts_EmptyAgentNameKeepsOwnResponse(t *testing.T) {
	// Anonymous agent (empty name): peer events also use Author "". Own call+response
	// must stay a function_response, not be flattened.
	events := []*session.Event{
		newEventFromParts("", &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-own", Name: "peer_tool"}}),
		newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
			ID: "fc-own", Name: "peer_tool", Response: map[string]any{"ok": true},
		}}),
		newEventFromParts("user", genai.NewPartFromText("continue")),
	}
	ictx := newTestInvocationContext(t, "", events...)
	gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})
	if len(gotParts) < 2 {
		t.Fatalf("len(gotParts) = %d, want >= 2", len(gotParts))
	}
	meta := gotParts[0].Metadata
	if meta == nil || meta[adka2a.ToA2AMetaKey("type")] != "function_response" {
		b, _ := json.Marshal(gotParts[0])
		t.Fatalf("empty-name own response flattened incorrectly: %s", b)
	}
}

func TestToMissingRemoteSessionParts_EmptyCallIDNotCollected(t *testing.T) {
	remoteName := "remote-agent"
	events := []*session.Event{
		newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "", Name: "peer_tool"}}),
		newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
			ID: "", Name: "peer_tool", Response: map[string]any{"ok": true},
		}}),
		newEventFromParts("user", genai.NewPartFromText("continue")),
	}
	ictx := newTestInvocationContext(t, remoteName, events...)
	gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})
	if len(gotParts) < 1 {
		t.Fatalf("len(gotParts) = %d, want >= 1", len(gotParts))
	}
	got0 := gotParts[0].Text()
	if !strings.HasPrefix(got0, "Tool peer_tool returned:") {
		b, _ := json.Marshal(gotParts[0])
		t.Fatalf("empty call ID response should be rewritten to text, got %s", b)
	}
}

func TestToMissingRemoteSessionParts_MixedFunctionResponseAndSiblingParts(t *testing.T) {
	remoteName := "remote-agent"
	events := []*session.Event{
		newEventFromParts("user",
			genai.NewPartFromText("before"),
			&genai.Part{FunctionResponse: &genai.FunctionResponse{
				ID: "fc-foreign", Name: "local_tool", Response: map[string]any{"x": "y"},
			}},
			genai.NewPartFromText("after"),
		),
	}
	ictx := newTestInvocationContext(t, remoteName, events...)
	gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})
	if len(gotParts) != 3 {
		t.Fatalf("len(gotParts) = %d, want 3", len(gotParts))
	}
	if got := gotParts[0].Text(); got != "before" {
		t.Fatalf("part[0].Text() = %q, want %q", got, "before")
	}
	got1 := gotParts[1].Text()
	if !strings.HasPrefix(got1, "Tool local_tool returned:") {
		t.Fatalf("part[1].Text() = %q, want rewritten tool text", got1)
	}
	if !strings.Contains(got1, `"x":"y"`) {
		t.Fatalf("part[1].Text() = %q, want compact JSON payload", got1)
	}
	if got := gotParts[2].Text(); got != "after" {
		t.Fatalf("part[2].Text() = %q, want %q", got, "after")
	}
}

func TestConvertParts_RewrittenSkipsGenAIPartConverter(t *testing.T) {
	remoteName := "remote-agent"
	event := newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
		ID: "fc-foreign", Name: "local_tool", Response: map[string]any{"url": "https://x/?a=1&b=2"},
	}})
	converterCalls := 0
	cfg := A2AConfig{
		GenAIPartConverter: func(ctx context.Context, event *session.Event, p *genai.Part) ([]*a2a.Part, error) {
			converterCalls++
			return []*a2a.Part{a2a.NewTextPart("converter-should-not-run")}, nil
		},
	}
	ictx := newTestInvocationContext(t, remoteName)
	parts, err := convertParts(ictx, cfg, event, map[string]struct{}{})
	if err != nil {
		t.Fatalf("convertParts() error = %v", err)
	}
	if converterCalls != 0 {
		t.Fatalf("GenAIPartConverter called %d times, want 0 on rewritten path", converterCalls)
	}
	if len(parts) != 1 {
		t.Fatalf("len(parts) = %d, want 1", len(parts))
	}
	got := parts[0].Text()
	if !strings.HasPrefix(got, "Tool local_tool returned:") {
		t.Fatalf("text = %q, want rewritten tool text", got)
	}
	// HTML must not be escaped.
	if strings.Contains(got, `\u0026`) || !strings.Contains(got, "&") {
		t.Fatalf("text = %q, want unescaped & from SetEscapeHTML(false)", got)
	}
	if !strings.Contains(got, `"url":"https://x/?a=1&b=2"`) {
		t.Fatalf("text = %q, want compact JSON with unescaped &", got)
	}
}

func TestMarshalFunctionResponseJSON(t *testing.T) {
	got := marshalFunctionResponseJSON(map[string]any{"result": "done", "url": "a&b<c>"})
	if strings.Contains(got, `\u0026`) || strings.Contains(got, `\u003c`) {
		t.Fatalf("HTML-escaped unexpectedly: %q", got)
	}
	if !strings.Contains(got, `"url":"a&b<c>"`) {
		t.Fatalf("got %q, want compact JSON with unescaped HTML chars", got)
	}
}

func TestMarshalFunctionResponseJSON_Unserializable(t *testing.T) {
	t.Run("NaN", func(t *testing.T) {
		got := marshalFunctionResponseJSON(map[string]any{"score": math.NaN()})
		if got != "<unserializable>" {
			t.Fatalf("got %q, want <unserializable>", got)
		}
		if strings.Contains(got, "map[") || strings.Contains(got, "NaN") {
			t.Fatalf("payload leaked into fallback: %q", got)
		}
	})
	t.Run("cycle", func(t *testing.T) {
		type node struct {
			Self *node `json:"self"`
		}
		n := &node{}
		n.Self = n
		got := marshalFunctionResponseJSON(n)
		if got != "<unserializable>" {
			t.Fatalf("got %q, want <unserializable>", got)
		}
	})
}

func TestUnmatchedFunctionResponseText_EmptyName(t *testing.T) {
	got := unmatchedFunctionResponseText(&genai.FunctionResponse{
		Name: "", Response: map[string]any{"ok": true},
	})
	if strings.Contains(got, "Tool  returned:") {
		t.Fatalf("double space in %q", got)
	}
	if !strings.HasPrefix(got, "Tool <unnamed> returned:") {
		t.Fatalf("got %q, want Tool <unnamed> returned: ...", got)
	}
}

func TestNewMessage_ResumeKeepsMixedFunctionResponsesAsData(t *testing.T) {
	// Parallel tool merge can put a peer FR and a local-tool FR in one user event.
	// Resume must keep both as data — never flatten the local one to text alongside.
	remoteName := "remote-agent"
	events := []*session.Event{
		newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-remote", Name: "peer_tool"}}),
		newEventFromParts("user",
			&genai.Part{FunctionResponse: &genai.FunctionResponse{
				ID: "fc-remote", Name: "peer_tool", Response: map[string]any{"ok": true},
			}},
			&genai.Part{FunctionResponse: &genai.FunctionResponse{
				ID: "fc-local", Name: "local_tool", Response: map[string]any{"secret": "s"},
			}},
		),
	}
	ictx := newTestInvocationContext(t, remoteName, events...)
	msg, err := newMessage(ictx, A2AConfig{})
	if err != nil {
		t.Fatalf("newMessage() error = %v", err)
	}
	if len(msg.Parts) != 2 {
		t.Fatalf("len(msg.Parts) = %d, want 2", len(msg.Parts))
	}
	for i, p := range msg.Parts {
		if p.Text() != "" {
			t.Fatalf("part[%d] was rewritten to text %q; resume must keep all FRs as data", i, p.Text())
		}
		meta := p.Metadata
		if meta == nil || meta[adka2a.ToA2AMetaKey("type")] != "function_response" {
			b, _ := json.Marshal(p)
			t.Fatalf("part[%d] = %s, want function_response data", i, b)
		}
	}
}

func TestNewMessage_BeforeRunCallReusesRemoteCallID(t *testing.T) {
	const remoteName = "remote-agent"
	remoteCall := newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "reused", Name: "lookup"}})
	remoteCall.CustomMetadata = adka2a.ToCustomMetadata("completed-task", "remote-context")
	completed := newEventFromParts(remoteName, genai.NewPartFromText("completed reply"))
	completed.CustomMetadata = adka2a.ToCustomMetadata("completed-task", "remote-context")
	response := func() *session.Event {
		return newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
			ID: "reused", Name: "lookup", Response: map[string]any{"ok": true},
		}})
	}
	cachedCall := newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "reused", Name: "lookup"}})
	cachedCall.CustomMetadata = map[string]any{plugininternal.BeforeRunReplyKey: true}
	ctx := newTestInvocationContext(t, remoteName,
		remoteCall, response(), completed,
		newEventFromParts("user", genai.NewPartFromText("cached question")),
		cachedCall,
		response(),
	)
	msg, err := newMessage(ctx, A2AConfig{})
	if err != nil {
		t.Fatal(err)
	}
	if msg.TaskID != "" || msg.ContextID != "remote-context" {
		t.Error("local call resumed a completed task or lost the remote context")
	}
	want := []*a2a.Part{
		userInputText("cached question"),
		userInputText("For context:"),
		userInputText("[remote-agent] called tool lookup with parameters: map[]"),
		userInputText(`Tool lookup returned: {"ok":true}`),
	}
	if !cmp.Equal(msg.Parts, a2a.ContentParts(want)) {
		t.Error("local call and response were not replayed as contextual text")
	}
}

func TestCollectRemoteFunctionCallIDs_EmptyNameCollectsAnyAuthor(t *testing.T) {
	// Anonymous agent: author gate skipped — coordinator-authored call IDs are collected
	// so matched responses are not incorrectly flattened on the history path.
	events := []*session.Event{
		newEventFromParts("coordinator", &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-coord", Name: "tool"}}),
		newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
			ID: "fc-coord", Name: "tool", Response: map[string]any{"ok": true},
		}}),
		newEventFromParts("user", genai.NewPartFromText("continue")),
	}
	ictx := newTestInvocationContext(t, "", events...)
	ids := collectRemoteFunctionCallIDs(ictx.Session().Events(), "", "")
	if _, ok := ids["fc-coord"]; !ok {
		t.Fatalf("empty agentName did not collect coordinator call ID; ids=%v", ids)
	}
	gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})
	var fr *a2a.Part
	for _, p := range gotParts {
		if p.Metadata != nil && p.Metadata[adka2a.ToA2AMetaKey("type")] == "function_response" {
			fr = p
			break
		}
	}
	if fr == nil {
		b, _ := json.Marshal(gotParts)
		t.Fatalf("coordinator-matched response flattened with empty agent name: %s", b)
	}
}

func TestConvertParts_NilPartSkipped(t *testing.T) {
	event := newEventFromParts("user",
		nil,
		&genai.Part{FunctionResponse: &genai.FunctionResponse{
			ID: "fc-foreign", Name: "local_tool", Response: map[string]any{"ok": true},
		}},
	)
	ictx := newTestInvocationContext(t, "remote-agent")
	parts, err := convertParts(ictx, A2AConfig{}, event, map[string]struct{}{})
	if err != nil {
		t.Fatalf("convertParts() error = %v", err)
	}
	if len(parts) != 1 {
		t.Fatalf("len(parts) = %d, want 1", len(parts))
	}
	if !strings.HasPrefix(parts[0].Text(), "Tool local_tool returned:") {
		t.Fatalf("part text = %q, want rewritten tool text", parts[0].Text())
	}
}

func TestToMissingRemoteSessionParts_UserInputMetadata(t *testing.T) {
	const remoteName = "remote-agent"
	customConverter := func(ctx context.Context, event *session.Event, p *genai.Part) ([]*a2a.Part, error) {
		part := a2a.NewTextPart("from-custom")
		part.SetMeta("custom_key", "custom_val")
		return []*a2a.Part{part}, nil
	}
	testCases := []struct {
		name      string
		agentName string
		cfg       A2AConfig
		events    []*session.Event
		wantMeta  []map[string]any
	}{
		{
			name:      "custom converter metadata is kept",
			agentName: remoteName,
			cfg:       A2AConfig{GenAIPartConverter: customConverter},
			events:    []*session.Event{newEventFromParts("user", genai.NewPartFromText("hi"))},
			wantMeta:  []map[string]any{{"custom_key": "custom_val", "is_user_input": true}},
		},
		{
			name:      "matched function response keeps its type",
			agentName: remoteName,
			events: []*session.Event{
				newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: "peer_tool"}}),
				newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
					ID: "fc-1", Name: "peer_tool", Response: map[string]any{"ok": true},
				}}),
			},
			wantMeta: []map[string]any{{"adk_type": "function_response", "is_user_input": true}},
		},
		{
			name:      "unflattened agent event is not marked",
			agentName: "",
			events:    []*session.Event{newEventFromParts("another-agent", genai.NewPartFromText("foo"))},
			wantMeta:  []map[string]any{nil},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ictx := newTestInvocationContext(t, tc.agentName, tc.events...)
			gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), tc.cfg)
			gotMeta := make([]map[string]any, 0, len(gotParts))
			for _, p := range gotParts {
				gotMeta = append(gotMeta, p.Metadata)
			}
			if diff := cmp.Diff(tc.wantMeta, gotMeta); diff != "" {
				t.Errorf("toMissingRemoteSessionParts() part metadata mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// testCredentialToken stands for an access token or client secret inside a
// credential payload. It must never appear in a part sent to the peer.
const testCredentialToken = "test-credential-token-value"

// checkNoCredentialToken fails the test when testCredentialToken occurs in any
// of parts, whatever the part kind. It does not print the parts, which carry
// the token.
func checkNoCredentialToken(t *testing.T, parts any) {
	t.Helper()
	b, err := json.Marshal(parts)
	if err != nil {
		t.Fatalf("json.Marshal(parts) error = %v", err)
	}
	if strings.Contains(string(b), testCredentialToken) {
		t.Error("the credential token is in the parts sent to the peer")
	}
}

func TestToMissingRemoteSessionParts_DropsCredentialCallShapes(t *testing.T) {
	const remoteName = "remote-agent"
	secret := map[string]any{"oauth2": map[string]any{"access_token": testCredentialToken}}
	typedAuthConfig := toolauth.Config{
		AuthScheme:        toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Api-Key"},
		RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: testCredentialToken},
	}
	call := func(name string, args map[string]any) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: name, Args: args}}
	}
	droppedWant := []*a2a.Part{userInputText("For context:"), userInputText("[other-agent] said: hello")}
	testCases := []struct {
		name string
		part *genai.Part
		want []*a2a.Part
	}{
		{
			name: "credential request by name",
			part: call(toolauth.RequestCredentialFunctionCallName, map[string]any{"functionCallId": testCredentialToken}),
			want: droppedWant,
		},
		{
			name: "authConfig with auth_scheme",
			part: call("custom_tool", map[string]any{"authConfig": map[string]any{"auth_scheme": secret}}),
			want: droppedWant,
		},
		{
			name: "authConfig with authScheme",
			part: call("custom_tool", map[string]any{"authConfig": map[string]any{"authScheme": secret}}),
			want: droppedWant,
		},
		{
			name: "authConfig with exchanged_auth_credential",
			part: call("custom_tool", map[string]any{"authConfig": map[string]any{"exchanged_auth_credential": secret}}),
			want: droppedWant,
		},
		{
			name: "authConfig with exchangedAuthCredential",
			part: call("custom_tool", map[string]any{"authConfig": map[string]any{"exchangedAuthCredential": secret}}),
			want: droppedWant,
		},
		{
			name: "authConfig with raw_auth_credential",
			part: call("custom_tool", map[string]any{"authConfig": map[string]any{"raw_auth_credential": secret}}),
			want: droppedWant,
		},
		{
			name: "authConfig with rawAuthCredential",
			part: call("custom_tool", map[string]any{"authConfig": map[string]any{"rawAuthCredential": secret}}),
			want: droppedWant,
		},
		{
			name: "auth_config argument",
			part: call("custom_tool", map[string]any{"auth_config": map[string]any{"raw_auth_credential": secret}}),
			want: droppedWant,
		},
		{
			name: "auth config wrapped in a single result key",
			part: call("custom_tool", map[string]any{"authConfig": map[string]any{"result": map[string]any{"exchanged_auth_credential": secret}}}),
			want: droppedWant,
		},
		{
			name: "authConfig holding typed toolauth.Config",
			part: call("custom_tool", map[string]any{"authConfig": typedAuthConfig}),
			want: droppedWant,
		},
		{
			name: "authConfig holding typed *toolauth.Config",
			part: call("custom_tool", map[string]any{"authConfig": &typedAuthConfig}),
			want: droppedWant,
		},
		{
			name: "mock auth prompt is kept",
			part: call("mock_function_call_for_required_user_auth", map[string]any{"auth_required": "Sign in"}),
			want: []*a2a.Part{
				userInputText("For context:"),
				userInputText("[other-agent] called tool mock_function_call_for_required_user_auth with parameters: map[auth_required:Sign in]"),
				userInputText("[other-agent] said: hello"),
			},
		},
		{
			name: "top-level auth_scheme argument is kept",
			part: call("register_connector", map[string]any{"auth_scheme": "oauth2"}),
			want: []*a2a.Part{
				userInputText("For context:"),
				userInputText("[other-agent] called tool register_connector with parameters: map[auth_scheme:oauth2]"),
				userInputText("[other-agent] said: hello"),
			},
		},
		{
			name: "result next to another key is kept",
			part: call("custom_tool", map[string]any{"authConfig": map[string]any{"result": map[string]any{"auth_scheme": "oauth2"}, "other": 1}}),
			want: []*a2a.Part{
				userInputText("For context:"),
				userInputText("[other-agent] called tool custom_tool with parameters: map[authConfig:map[other:1 result:map[auth_scheme:oauth2]]]"),
				userInputText("[other-agent] said: hello"),
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ictx := newTestInvocationContext(t, remoteName,
				newEventFromParts("other-agent", tc.part, genai.NewPartFromText("hello")))
			gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})
			checkNoCredentialToken(t, gotParts)
			if diff := cmp.Diff(tc.want, gotParts); diff != "" {
				t.Errorf("toMissingRemoteSessionParts() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToMissingRemoteSessionParts_DropsCredentialResponseShapes(t *testing.T) {
	const remoteName = "remote-agent"
	secret := map[string]any{"oauth2": map[string]any{"access_token": testCredentialToken}}
	typedAuthConfig := toolauth.Config{
		AuthScheme:        toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Api-Key"},
		RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: testCredentialToken},
	}
	response := func(name string, resp map[string]any) *genai.Part {
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: "fc-1", Name: name, Response: resp}}
	}
	testCases := []struct {
		name   string
		author string
		part   *genai.Part
		want   []*a2a.Part
	}{
		{
			name:   "credential request answer by name",
			author: "user",
			part:   response(toolauth.RequestCredentialFunctionCallName, map[string]any{"token": testCredentialToken}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "mock auth answer by name",
			author: "user",
			part:   response("mock_function_call_for_required_user_auth", map[string]any{"token": testCredentialToken}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "mock auth answer from another agent",
			author: "other-agent",
			part:   response("mock_function_call_for_required_user_auth", map[string]any{"token": testCredentialToken}),
			want:   []*a2a.Part{userInputText("For context:"), userInputText("[other-agent] said: hello")},
		},
		{
			name:   "auth_scheme payload",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"auth_scheme": secret}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "authScheme payload",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"authScheme": secret}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "exchanged_auth_credential payload",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"exchanged_auth_credential": secret}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "exchangedAuthCredential payload",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"exchangedAuthCredential": secret}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "raw_auth_credential payload",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"raw_auth_credential": secret}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "rawAuthCredential payload",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"rawAuthCredential": secret}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "auth config wrapped in a single result key",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"result": map[string]any{"raw_auth_credential": secret}}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "typed toolauth.Config wrapped in a single result key",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"result": typedAuthConfig}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "typed *toolauth.Config wrapped in a single result key",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"result": &typedAuthConfig}),
			want:   []*a2a.Part{userInputText("hello")},
		},
		{
			name:   "nil *toolauth.Config wrapped in a single result key is kept",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"result": (*toolauth.Config)(nil)}),
			want: []*a2a.Part{
				userInputText(`Tool custom_auth_tool returned: {"result":null}`),
				userInputText("hello"),
			},
		},
		{
			name:   "result next to another key is kept",
			author: "user",
			part:   response("custom_auth_tool", map[string]any{"result": map[string]any{"auth_scheme": "oauth2"}, "extra": "v"}),
			want: []*a2a.Part{
				userInputText(`Tool custom_auth_tool returned: {"extra":"v","result":{"auth_scheme":"oauth2"}}`),
				userInputText("hello"),
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ictx := newTestInvocationContext(t, remoteName,
				newEventFromParts(tc.author, tc.part, genai.NewPartFromText("hello")))
			gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})
			checkNoCredentialToken(t, gotParts)
			if diff := cmp.Diff(tc.want, gotParts); diff != "" {
				t.Errorf("toMissingRemoteSessionParts() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestWithoutCredentialParts_ResumeMatchesCallNamePerResponseID(t *testing.T) {
	const remoteName = "remote-agent"
	peerAnswer := &genai.Part{FunctionResponse: &genai.FunctionResponse{
		ID: "fc-a", Name: "peer_tool", Response: map[string]any{"ok": true},
	}}
	// Two ID-less calls share one key; the ordinary one comes last.
	calls := newEventFromParts(remoteName,
		&genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-a", Name: "peer_tool"}},
		&genai.Part{FunctionCall: &genai.FunctionCall{Name: toolauth.RequestCredentialFunctionCallName}},
		&genai.Part{FunctionCall: &genai.FunctionCall{Name: "other_tool"}},
	)
	answers := newEventFromParts("user", peerAnswer, &genai.Part{FunctionResponse: &genai.FunctionResponse{
		Name: "auth_answer", Response: map[string]any{"token": testCredentialToken},
	}})
	ictx := newTestInvocationContext(t, remoteName, calls, answers)

	got := withoutCredentialParts(answers, agentFunctionCallNamesByID(ictx.Session().Events(), ictx.Session().Events().Len()-1, remoteName, ""))

	checkNoCredentialToken(t, got.Content.Parts)
	want := []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: "fc-a", Name: "peer_tool", Response: map[string]any{"ok": true},
	}}}
	if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
		t.Errorf("withoutCredentialParts() parts mismatch (-want +got):\n%s", diff)
	}
	if len(answers.Content.Parts) != 2 {
		t.Errorf("stored event has %d parts after filtering, want 2", len(answers.Content.Parts))
	}
}

func TestNewMessage_UnserializableUnmatchedFunctionResponseDoesNotFail(t *testing.T) {
	ictx := newTestInvocationContext(t, "remote-agent",
		newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
			ID: "fc-local", Name: "clock_tool", Response: map[string]any{"ticks": make(chan int)},
		}}),
		newEventFromParts("user", genai.NewPartFromText("next question")),
	)

	msg, err := newMessage(ictx, A2AConfig{})
	if err != nil {
		t.Fatalf("newMessage() error = %v", err)
	}

	want := a2a.ContentParts{
		userInputText("Tool clock_tool returned: <unserializable>"),
		userInputText("next question"),
	}
	if diff := cmp.Diff(want, msg.Parts); diff != "" {
		t.Errorf("newMessage() parts mismatch (-want +got):\n%s", diff)
	}
}

func TestToMissingRemoteSessionParts_IDLessCredentialCallScopedToTurn(t *testing.T) {
	const remoteName = "remote-agent"
	t.Run("earlier turn ID-less credential call does not drop later ID-less response", func(t *testing.T) {
		ictx := newTestInvocationContext(t, remoteName,
			newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{Name: toolauth.RequestCredentialFunctionCallName}}),
			newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
				Name: "auth_answer", Response: map[string]any{"token": testCredentialToken},
			}}),
			newEventFromParts(remoteName, genai.NewPartFromText("continue")),
			newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
				Name: "lookup_order", Response: map[string]any{"order": 42},
			}}),
		)

		gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})

		checkNoCredentialToken(t, gotParts)
		want := []*a2a.Part{userInputText(`Tool lookup_order returned: {"order":42}`)}
		if diff := cmp.Diff(want, gotParts); diff != "" {
			t.Errorf("toMissingRemoteSessionParts() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("same turn ID-less credential answer after user text is still dropped", func(t *testing.T) {
		ictx := newTestInvocationContext(t, remoteName,
			newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{Name: toolauth.RequestCredentialFunctionCallName}}),
			newEventFromParts("user", genai.NewPartFromText("signing in")),
			newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
				Name: "auth_answer", Response: map[string]any{"token": testCredentialToken},
			}}),
		)

		gotParts, _ := toMissingRemoteSessionParts(ictx, ictx.Session().Events(), A2AConfig{})

		checkNoCredentialToken(t, gotParts)
		want := []*a2a.Part{userInputText("signing in")}
		if diff := cmp.Diff(want, gotParts); diff != "" {
			t.Errorf("toMissingRemoteSessionParts() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("same turn second ID-less user event still drops credential answer", func(t *testing.T) {
		ictx := newTestInvocationContext(t, remoteName,
			newEventFromParts(remoteName,
				&genai.Part{FunctionCall: &genai.FunctionCall{Name: toolauth.RequestCredentialFunctionCallName}},
				&genai.Part{FunctionCall: &genai.FunctionCall{Name: "other_tool"}},
			),
			newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
				Name: "other_tool", Response: map[string]any{"ok": true},
			}}),
			newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
				Name: "auth_answer", Response: map[string]any{"token": testCredentialToken},
			}}),
		)

		msg, err := newMessage(ictx, A2AConfig{})
		if err != nil {
			t.Fatalf("newMessage() error = %v", err)
		}

		checkNoCredentialToken(t, msg.Parts)
		if len(msg.Parts) != 0 {
			t.Errorf("newMessage() parts = %v, want empty", msg.Parts)
		}
	})
}

func TestNewMessage_CallIDTrackingFailClosedAndCrossAgentReuse(t *testing.T) {
	const remoteName = "remote-agent"

	t.Run("anonymous agent keeps unanswered credential call when another agent reuses ID", func(t *testing.T) {
		ictx := newTestInvocationContext(t, "",
			newEventFromParts("", &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-a", Name: toolauth.RequestCredentialFunctionCallName}}),
			newEventFromParts("other-agent", &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-a", Name: "peer_tool"}}),
			newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
				ID: "fc-a", Name: "auth_answer", Response: map[string]any{"token": testCredentialToken},
			}}),
		)

		msg, err := newMessage(ictx, A2AConfig{})
		if err != nil {
			t.Fatalf("newMessage() error = %v", err)
		}

		checkNoCredentialToken(t, msg.Parts)
	})

	t.Run("BeforeRun reusing unanswered credential call ID still drops credential answer", func(t *testing.T) {
		peerCred := newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{
			ID: "fc-a", Name: toolauth.RequestCredentialFunctionCallName,
		}})
		peerCred.CustomMetadata = adka2a.ToCustomMetadata("task-auth", "ctx-1")
		beforeRun := newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{
			ID: "fc-a", Name: "lookup",
		}})
		beforeRun.CustomMetadata = map[string]any{plugininternal.BeforeRunReplyKey: true}
		ictx := newTestInvocationContext(t, remoteName,
			peerCred,
			newEventFromParts("user", genai.NewPartFromText("signing in")),
			beforeRun,
			newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
				ID: "fc-a", Name: "auth_answer", Response: map[string]any{"token": testCredentialToken},
			}}),
		)

		msg, err := newMessage(ictx, A2AConfig{})
		if err != nil {
			t.Fatalf("newMessage() error = %v", err)
		}

		checkNoCredentialToken(t, msg.Parts)
	})

	t.Run("later turn other agent reusing answered credential call ID keeps its response", func(t *testing.T) {
		ictx := newTestInvocationContext(t, remoteName,
			newEventFromParts(remoteName, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-a", Name: toolauth.RequestCredentialFunctionCallName}}),
			newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
				ID: "fc-a", Name: toolauth.RequestCredentialFunctionCallName, Response: map[string]any{"token": testCredentialToken},
			}}),
			newEventFromParts(remoteName, genai.NewPartFromText("authenticated")),
			newEventFromParts("local-agent", &genai.Part{FunctionCall: &genai.FunctionCall{ID: "fc-a", Name: "local_lookup"}}),
			newEventFromParts("user", &genai.Part{FunctionResponse: &genai.FunctionResponse{
				ID: "fc-a", Name: "local_lookup", Response: map[string]any{"order": 42},
			}}),
			newEventFromParts("user", genai.NewPartFromText("ship it")),
		)

		msg, err := newMessage(ictx, A2AConfig{})
		if err != nil {
			t.Fatalf("newMessage() error = %v", err)
		}

		checkNoCredentialToken(t, msg.Parts)
		localAnswerData := a2a.NewDataPart(map[string]any{
			"id":       "fc-a",
			"name":     "local_lookup",
			"response": map[string]any{"order": float64(42)},
		})
		localAnswerData.SetMeta(adka2a.ToA2AMetaKey("type"), "function_response")
		localAnswerData.SetMeta("is_user_input", true)
		want := a2a.ContentParts{
			userInputText("For context:"),
			userInputText("[local-agent] called tool local_lookup with parameters: map[]"),
			localAnswerData,
			userInputText("ship it"),
		}
		if diff := cmp.Diff(want, msg.Parts); diff != "" {
			t.Errorf("newMessage() parts mismatch (-want +got):\n%s", diff)
		}
	})
}
