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
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

// legacyConversion is one recorded result of a legacy event converter call.
type legacyConversion struct {
	events []a2a.Event
	err    error
}

// recordLegacyConversions runs a legacy-stream execution of events whose LegacyEventConverter calls convert and
// records each result. The converter returns nothing to the executor, so the recorded events are exactly what
// convert produced. cfg supplies the other settings; its RunnerProvider is replaced.
func recordLegacyConversions(t *testing.T, cfg ExecutorConfig, convert LegacyEventConverter, events ...*session.Event) []legacyConversion {
	t.Helper()
	var got []legacyConversion
	cfg.RunnerProvider = newScriptedRun(events...).provider()
	cfg.LegacyEventConverter = func(ctx InterceptorContext, event *session.Event, partConverter GenAIPartConverter) ([]a2a.Event, error) {
		converted, err := convert(ctx, event, partConverter)
		got = append(got, legacyConversion{events: converted, err: err})
		return nil, nil
	}
	res := collect(t.Context(), NewExecutor(cfg), newHookRequest())
	if len(res.errs) != 0 {
		t.Fatalf("Execute() errors = %v, want none", res.errs)
	}
	if len(got) != len(events) {
		t.Fatalf("LegacyEventConverter called %d times, want %d (events %v)", len(got), len(events), describe(res.events))
	}
	return got
}

// convertLegacyEvent returns what LegacyEventToA2AEvents returns for event inside a legacy execution.
func convertLegacyEvent(t *testing.T, event *session.Event, partConverter GenAIPartConverter) ([]a2a.Event, error) {
	t.Helper()
	got := recordLegacyConversions(t, ExecutorConfig{GenAIPartConverter: partConverter}, LegacyEventToA2AEvents, event)
	return got[0].events, got[0].err
}

// legacyUpdate is the part of a status update the converter tests compare.
type legacyUpdate struct {
	State        a2a.TaskState
	Role         a2a.MessageRole
	Texts        []string
	MsgMeta      map[string]any
	MsgTaskID    a2a.TaskID
	MsgContextID string
	TaskID       a2a.TaskID
	ContextID    string
	ErrorCode    any
}

func summarizeLegacyUpdates(t *testing.T, events []a2a.Event) []legacyUpdate {
	t.Helper()
	var out []legacyUpdate
	for i, event := range events {
		update, ok := event.(*a2a.TaskStatusUpdateEvent)
		if !ok {
			t.Fatalf("event %d = %T, want *a2a.TaskStatusUpdateEvent", i, event)
		}
		u := legacyUpdate{State: update.Status.State, TaskID: update.TaskID, ContextID: update.ContextID, ErrorCode: update.Metadata["adk_error_code"]}
		if msg := update.Status.Message; msg != nil {
			u.Role, u.MsgMeta, u.MsgTaskID, u.MsgContextID = msg.Role, msg.Metadata, msg.TaskID, msg.ContextID
			for _, part := range msg.Parts {
				if part.Text() != "" {
					u.Texts = append(u.Texts, part.Text())
				}
			}
		}
		out = append(out, u)
	}
	return out
}

func identifiedEvent() *session.Event {
	return &session.Event{ID: "ev-1", InvocationID: "inv-1", Author: "agent-a"}
}

// Fails if: an error message without a code gives a failed update; the default text changes; adk_error_code is
// missing from the message metadata; the content update comes first; the failed message carries the task ids.
func TestLegacyEventToA2AEvents_ErrorCode(t *testing.T) {
	withError := func(code, msg string, texts ...string) *session.Event {
		ev := identifiedEvent()
		ev.ErrorCode, ev.ErrorMessage = code, msg
		if len(texts) > 0 {
			ev.LLMResponse.Content = genai.NewContentFromText(texts[0], genai.RoleModel)
		}
		return ev
	}
	failed := func(text string) legacyUpdate {
		return legacyUpdate{
			State: a2a.TaskStateFailed, Role: a2a.MessageRoleAgent, Texts: []string{text},
			MsgMeta: map[string]any{"adk_error_code": "E1"}, TaskID: hookTaskID, ContextID: hookContextID, ErrorCode: "E1",
		}
	}
	testCases := []struct {
		name  string
		event *session.Event
		want  []legacyUpdate
	}{
		{name: "code and message", event: withError("E1", "boom"), want: []legacyUpdate{failed("boom")}},
		{name: "code without message", event: withError("E1", ""), want: []legacyUpdate{failed("An error occurred during processing")}},
		{name: "message without code", event: withError("", "boom"), want: nil},
		{
			name:  "code and content",
			event: withError("E1", "boom", "hello"),
			want: []legacyUpdate{
				failed("boom"),
				{State: a2a.TaskStateWorking, Role: a2a.MessageRoleAgent, Texts: []string{"hello"}, TaskID: hookTaskID, ContextID: hookContextID, ErrorCode: "E1"},
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			events, err := convertLegacyEvent(t, tc.event, nil)
			if err != nil {
				t.Fatalf("LegacyEventToA2AEvents() error = %v", err)
			}
			if diff := cmp.Diff(tc.want, summarizeLegacyUpdates(t, events)); diff != "" {
				t.Errorf("LegacyEventToA2AEvents() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: the author is ignored for the role; a credential request does not give auth-required; the state
// follows only the last call; the long-running marker is set on every call or on none; partial events are
// skipped.
func TestLegacyEventToA2AEvents_ContentUpdate(t *testing.T) {
	call := func(id, name string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: name}}
	}
	event := func(author string, partial bool, longRunning []string, parts ...*genai.Part) *session.Event {
		ev := &session.Event{Author: author, LongRunningToolIDs: longRunning}
		ev.LLMResponse = modelResponseFromParts(parts...)
		ev.Partial = partial
		return ev
	}
	unmarkedCall := func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
		p := a2a.NewDataPart(map[string]any{"id": part.FunctionCall.ID, "name": part.FunctionCall.Name})
		p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionCall)
		return []*a2a.Part{p}, nil
	}
	type want struct {
		Role    a2a.MessageRole
		State   a2a.TaskState
		Markers []bool
	}
	testCases := []struct {
		name          string
		event         *session.Event
		partConverter GenAIPartConverter
		want          want
	}{
		{name: "user author", event: event("user", false, nil, genai.NewPartFromText("q")), want: want{Role: a2a.MessageRoleUser, State: a2a.TaskStateWorking}},
		{name: "agent author", event: event("agent-a", false, nil, genai.NewPartFromText("a")), want: want{Role: a2a.MessageRoleAgent, State: a2a.TaskStateWorking}},
		{name: "partial event", event: event("agent-a", true, nil, genai.NewPartFromText("a")), want: want{Role: a2a.MessageRoleAgent, State: a2a.TaskStateWorking}},
		{
			name:  "long-running call",
			event: event("agent-a", false, []string{"c1"}, call("c1", "ask")),
			want:  want{Role: a2a.MessageRoleAgent, State: a2a.TaskStateInputRequired, Markers: []bool{true}},
		},
		{
			name:          "long-running call from a custom part converter",
			event:         event("agent-a", false, []string{"c1"}, call("c1", "ask")),
			partConverter: unmarkedCall,
			want:          want{Role: a2a.MessageRoleAgent, State: a2a.TaskStateInputRequired, Markers: []bool{true}},
		},
		{
			name:  "long-running credential request",
			event: event("agent-a", false, []string{"c1"}, call("c1", "adk_request_credential")),
			want:  want{Role: a2a.MessageRoleAgent, State: a2a.TaskStateAuthRequired, Markers: []bool{true}},
		},
		{
			name:  "credential request that is not long-running",
			event: event("agent-a", false, nil, call("c1", "adk_request_credential")),
			want:  want{Role: a2a.MessageRoleAgent, State: a2a.TaskStateWorking, Markers: []bool{false}},
		},
		{
			name:  "plain call beside a long-running call",
			event: event("agent-a", false, []string{"c2"}, genai.NewPartFromText("t"), call("c1", "plain"), call("c2", "ask")),
			want:  want{Role: a2a.MessageRoleAgent, State: a2a.TaskStateInputRequired, Markers: []bool{false, true}},
		},
		{
			name:  "credential request before another long-running call",
			event: event("agent-a", false, []string{"c1", "c2"}, call("c1", "adk_request_credential"), call("c2", "ask")),
			want:  want{Role: a2a.MessageRoleAgent, State: a2a.TaskStateAuthRequired, Markers: []bool{true, true}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			events, err := convertLegacyEvent(t, tc.event, tc.partConverter)
			if err != nil {
				t.Fatalf("LegacyEventToA2AEvents() error = %v", err)
			}
			if len(events) != 1 {
				t.Fatalf("LegacyEventToA2AEvents() returned %d events, want 1", len(events))
			}
			update, ok := events[0].(*a2a.TaskStatusUpdateEvent)
			if !ok || update.Status.Message == nil {
				t.Fatalf("LegacyEventToA2AEvents() event = %#v, want a status update with a message", events[0])
			}
			got := want{Role: update.Status.Message.Role, State: update.Status.State}
			for _, part := range update.Status.Message.Parts {
				if _, ok := functionCallData(part); ok {
					got.Markers = append(got.Markers, part.Meta()["adk_is_long_running"] == true)
				}
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("LegacyEventToA2AEvents() update mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: an update with an empty message is returned; an event with only actions gives an update.
func TestLegacyEventToA2AEvents_NoUpdateWithoutParts(t *testing.T) {
	dropAll := func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) { return nil, nil }
	actionsOnly := &session.Event{Author: "agent-a"}
	actionsOnly.Actions = session.EventActions{Escalate: true, TransferToAgent: "b"}
	testCases := []struct {
		name          string
		event         *session.Event
		partConverter GenAIPartConverter
	}{
		{name: "no content", event: &session.Event{Author: "agent-a"}},
		{name: "content without parts", event: &session.Event{Author: "agent-a", LLMResponse: modelResponseFromParts()}},
		{name: "actions only", event: actionsOnly},
		{name: "every part converted to nothing", event: textEvent("t"), partConverter: dropAll},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			events, err := convertLegacyEvent(t, tc.event, tc.partConverter)
			if err != nil {
				t.Fatalf("LegacyEventToA2AEvents() error = %v", err)
			}
			if len(events) != 0 {
				t.Errorf("LegacyEventToA2AEvents() = %v, want no event", describe(events))
			}
		})
	}
}

// Fails if: adk_event_id or the resolved session id is missing; custom metadata is a map or keeps a reserved
// key; the actions are copied whole; grounding or usage metadata are strings.
func TestLegacyEventToA2AEvents_Metadata(t *testing.T) {
	t.Run("every field", func(t *testing.T) {
		ev := identifiedEvent()
		ev.Branch = "root.child"
		ev.LLMResponse = modelResponseFromParts(genai.NewPartFromText("t"))
		ev.GroundingMetadata = &genai.GroundingMetadata{WebSearchQueries: []string{"q1"}}
		ev.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 3, CandidatesTokenCount: 4, TotalTokenCount: 7}
		ev.CustomMetadata = map[string]any{"k": "v", "n": 1, "__adk_internal_x": true}
		ev.Actions.Escalate = true
		ev.Actions.StateDelta = map[string]any{"api_token": "secret-state-token"}
		ev.Actions.RequestedAuthConfigs = map[string]toolauth.Config{"call-1": {
			RawAuthCredential: &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2:   &toolauth.OAuth2Auth{ClientID: "cid", ClientSecret: "client-secret-123"},
			},
		}}

		events, err := convertLegacyEvent(t, ev, nil)

		if err != nil || len(events) != 1 {
			t.Fatalf("LegacyEventToA2AEvents() = %d events, error %v; want 1 event", len(events), err)
		}
		want := map[string]any{
			"adk_app_name":           hookAppName,
			"adk_user_id":            hookUserID,
			"adk_session_id":         hookContextID,
			"adk_invocation_id":      "inv-1",
			"adk_author":             "agent-a",
			"adk_event_id":           "ev-1",
			"adk_branch":             "root.child",
			"adk_grounding_metadata": map[string]any{"webSearchQueries": []any{"q1"}},
			"adk_usage_metadata":     map[string]any{"promptTokenCount": 3.0, "candidatesTokenCount": 4.0, "totalTokenCount": 7.0},
			"adk_custom_metadata":    `{"k":"v","n":1}`,
			"adk_actions":            map[string]any{"escalate": true},
		}
		if diff := cmp.Diff(want, events[0].Meta()); diff != "" {
			t.Errorf("update metadata mismatch (-want +got):\n%s", diff)
		}
		js, err := json.Marshal(events[0])
		if err != nil {
			t.Fatalf("json.Marshal() error = %v", err)
		}
		for _, s := range []string{"secret-state-token", "client-secret-123", "stateDelta", "requestedAuthConfigs"} {
			if strings.Contains(string(js), s) {
				t.Errorf("update JSON contains %q", s)
			}
		}
	})

	t.Run("identity only", func(t *testing.T) {
		ev := &session.Event{ID: "ev-1", Author: "agent-a", LLMResponse: modelResponseFromParts(genai.NewPartFromText("t"))}

		events, err := convertLegacyEvent(t, ev, nil)

		if err != nil || len(events) != 1 {
			t.Fatalf("LegacyEventToA2AEvents() = %d events, error %v; want 1 event", len(events), err)
		}
		want := map[string]any{
			"adk_app_name":      hookAppName,
			"adk_user_id":       hookUserID,
			"adk_session_id":    hookContextID,
			"adk_invocation_id": "",
			"adk_author":        "agent-a",
			"adk_event_id":      "ev-1",
		}
		if diff := cmp.Diff(want, events[0].Meta()); diff != "" {
			t.Errorf("update metadata mismatch (-want +got):\n%s", diff)
		}
	})
}

// noRequestContext is an InterceptorContext whose RequestContext is nil.
type noRequestContext struct{ InterceptorContext }

func (noRequestContext) RequestContext() *a2asrv.ExecutorContext { return nil }

// Fails if: a nil event returns no error; a part conversion failure is swallowed or leaves the failed update of
// the same event; unencodable custom metadata is accepted; a missing context or request context is not reported
// before conversion.
func TestLegacyEventToA2AEvents_Failures(t *testing.T) {
	errBoom := errors.New("boom")
	failing := func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) { return nil, errBoom }
	coded := textEvent("t")
	coded.ErrorCode = "E1"
	unencodable := textEvent("t")
	unencodable.CustomMetadata = map[string]any{"ch": make(chan int)}
	testCases := []struct {
		name          string
		convert       LegacyEventConverter
		partConverter GenAIPartConverter
		event         *session.Event
		wantErr       string
		wantErrIs     error
		wantPrefix    bool
	}{
		{
			name: "nil event",
			convert: func(ctx InterceptorContext, _ *session.Event, pc GenAIPartConverter) ([]a2a.Event, error) {
				return LegacyEventToA2AEvents(ctx, nil, pc)
			},
			event:   textEvent("t"),
			wantErr: "event not provided",
		},
		{name: "part converter failure", convert: LegacyEventToA2AEvents, partConverter: failing, event: coded, wantErrIs: errBoom},
		{name: "unencodable custom metadata", convert: LegacyEventToA2AEvents, event: unencodable, wantErr: "event metadata conversion failed: ", wantPrefix: true},
		{
			name: "nil context",
			convert: func(_ InterceptorContext, ev *session.Event, pc GenAIPartConverter) ([]a2a.Event, error) {
				return LegacyEventToA2AEvents(nil, ev, pc)
			},
			event:   textEvent("t"),
			wantErr: "interceptor context not provided",
		},
		{
			name: "nil event and nil context",
			convert: func(InterceptorContext, *session.Event, GenAIPartConverter) ([]a2a.Event, error) {
				return LegacyEventToA2AEvents(nil, nil, nil)
			},
			event:   textEvent("t"),
			wantErr: "event not provided",
		},
		{
			name: "nil request context",
			convert: func(ctx InterceptorContext, ev *session.Event, pc GenAIPartConverter) ([]a2a.Event, error) {
				return LegacyEventToA2AEvents(noRequestContext{ctx}, ev, pc)
			},
			event:   textEvent("t"),
			wantErr: "interceptor context not provided",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := recordLegacyConversions(t, ExecutorConfig{GenAIPartConverter: tc.partConverter}, tc.convert, tc.event)[0]

			if got.err == nil {
				t.Fatalf("LegacyEventToA2AEvents() error = nil, want an error (events %v)", describe(got.events))
			}
			switch {
			case tc.wantErrIs != nil:
				if !errors.Is(got.err, tc.wantErrIs) {
					t.Errorf("LegacyEventToA2AEvents() error = %v, want one wrapping %v", got.err, tc.wantErrIs)
				}
			case tc.wantPrefix:
				if !strings.HasPrefix(got.err.Error(), tc.wantErr) {
					t.Errorf("LegacyEventToA2AEvents() error = %q, want prefix %q", got.err, tc.wantErr)
				}
			default:
				if got.err.Error() != tc.wantErr {
					t.Errorf("LegacyEventToA2AEvents() error = %q, want %q", got.err, tc.wantErr)
				}
			}
			if len(got.events) != 0 {
				t.Errorf("LegacyEventToA2AEvents() events = %v, want none", describe(got.events))
			}
		})
	}
}
