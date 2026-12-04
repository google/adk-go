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
	"testing"

	"github.com/a2aproject/a2a-go/a2a"
	"github.com/a2aproject/a2a-go/a2asrv"
	a2av2 "github.com/a2aproject/a2a-go/v2/a2a"
	a2asrvv2 "github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	v2 "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// withADKExtensionHeader returns ctx with a v0.3 call context whose X-A2A-Extensions header lists
// [v2.ADKExtensionURI], so that the default stream mode runs the new stream.
func withADKExtensionHeader(ctx context.Context) context.Context {
	ctx, _ = a2asrv.WithCallContext(ctx, a2asrv.NewRequestMeta(map[string][]string{"X-A2A-Extensions": {v2.ADKExtensionURI}}))
	return ctx
}

// functionCallEvent is a model event holding one function call part per call, in order; the calls whose ids are
// in longRunning are long-running.
func functionCallEvent(longRunning []string, calls ...*genai.FunctionCall) *session.Event {
	parts := make([]*genai.Part, len(calls))
	for i, call := range calls {
		parts[i] = &genai.Part{FunctionCall: call}
	}
	return &session.Event{
		Author:             "test",
		LongRunningToolIDs: longRunning,
		LLMResponse:        model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: parts}},
	}
}

// statusTexts returns the text parts of the status message of update, in order.
func statusTexts(update *a2a.TaskStatusUpdateEvent) []string {
	if update.Status.Message == nil {
		return nil
	}
	var texts []string
	for _, part := range update.Status.Message.Parts {
		if text, ok := part.(a2a.TextPart); ok {
			texts = append(texts, text.Text)
		}
	}
	return texts
}

// Fails if: toExecutorContext copies X-A2A-Extensions under its v0.3 name, which the v2 executor does not read; or
// NewExecutor does not pass Stream to the v2 executor.
func TestExecutor_Execute_StreamModeSelectsTheV03Stream(t *testing.T) {
	legacy := []string{"task:submitted", "status:working:false", "status:working:false", "artifact", "status:completed:true"}
	newStream := []string{"task:submitted", "status:working:false", "artifact", "status:completed:true"}
	testCases := []struct {
		name   string
		stream StreamMode
		meta   map[string][]string
		want   []string
	}{
		{name: "no header", meta: map[string][]string{}, want: legacy},
		{name: "header lists the extension", meta: map[string][]string{"X-A2A-Extensions": {v2.ADKExtensionURI}}, want: newStream},
		{name: "lowercase header", meta: map[string][]string{"x-a2a-extensions": {v2.ADKExtensionURI}}, want: newStream},
		{name: "comma-separated header", meta: map[string][]string{"X-A2A-Extensions": {"https://example.com/other," + v2.ADKExtensionURI}}, want: newStream},
		{name: "legacy mode with the header", stream: StreamLegacy, meta: map[string][]string{"X-A2A-Extensions": {v2.ADKExtensionURI}}, want: legacy},
		{name: "new mode without the header", stream: StreamNew, meta: map[string][]string{}, want: newStream},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, _ := a2asrv.WithCallContext(t.Context(), a2asrv.NewRequestMeta(tc.meta))
			runner := &fakeRunner{events: []*session.Event{textEvent("hi")}}

			events := execute(ctx, t, ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: runner.provider(), Stream: tc.stream}, newWrapperRequest())

			if diff := cmp.Diff(tc.want, describeLegacy(events)); diff != "" {
				t.Errorf("queue events mismatch (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("unknown stream mode", func(t *testing.T) {
		meta := map[string][]string{"X-A2A-Extensions": {v2.ADKExtensionURI}}
		ctx, callCtx := a2asrv.WithCallContext(t.Context(), a2asrv.NewRequestMeta(meta))
		runner := &fakeRunner{events: []*session.Event{textEvent("hi")}}
		queue := &recordingQueue{}

		err := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: runner.provider(), Stream: StreamMode("bogus")}).Execute(ctx, newWrapperRequest(), queue)

		if err == nil || err.Error() != `unknown stream mode "bogus"` {
			t.Errorf("Execute() error = %v, want %q", err, `unknown stream mode "bogus"`)
		}
		if len(queue.events) != 0 {
			t.Errorf("queue events = %v, want none", describeLegacy(queue.events))
		}
		if got := callCtx.Extensions().ActivatedURIs(); len(got) != 0 {
			t.Errorf("ActivatedURIs() = %v, want none", got)
		}
	})
}

type firstWriteQueue struct {
	recordingQueue
	callCtx      *a2asrv.CallContext
	atFirstWrite []string
}

func (q *firstWriteQueue) Write(ctx context.Context, event a2a.Event) error {
	if len(q.events) == 0 {
		q.atFirstWrite = q.callCtx.Extensions().ActivatedURIs()
	}
	return q.recordingQueue.Write(ctx, event)
}

func activateFromBeforeAgent(uri string) ExecuteInterceptor {
	return ExecuteInterceptor{BeforeAgent: func(ctx context.Context, reqCtx *a2asrv.RequestContext) (*a2asrv.RequestContext, error) {
		extensions, ok := a2asrvv2.ExtensionsFrom(ctx)
		if !ok {
			return nil, errors.New("no call context")
		}
		extensions.Activate(&a2av2.AgentExtension{URI: uri})
		return reqCtx, nil
	}}
}

// Fails if: the wrapper does not report what the v2 executor activated; it reports activation only after the stream
// ends; it copies only ADKExtensionURI; or it activates on the v0.3 call context by the v0.3 Requested, which does
// not split a comma-separated header value.
func TestExecutor_Execute_ActivationMatchesTheStreamThatRan(t *testing.T) {
	const otherExtensionURI = "https://example.com/other"
	testCases := []struct {
		name         string
		stream       StreamMode
		header       []string
		interceptors []ExecuteInterceptor
		want         []string
	}{
		{name: "default mode, header lists the extension", header: []string{v2.ADKExtensionURI}, want: []string{v2.ADKExtensionURI}},
		{name: "default mode, comma-separated header", header: []string{otherExtensionURI + "," + v2.ADKExtensionURI}, want: []string{v2.ADKExtensionURI}},
		{name: "default mode, comma and space separated header", header: []string{otherExtensionURI + ", " + v2.ADKExtensionURI}, want: []string{v2.ADKExtensionURI}},
		{name: "legacy mode, header lists the extension", stream: StreamLegacy, header: []string{v2.ADKExtensionURI}, want: []string{}},
		{name: "new mode, header lists the extension", stream: StreamNew, header: []string{v2.ADKExtensionURI}, want: []string{v2.ADKExtensionURI}},
		{name: "new mode, no header", stream: StreamNew, want: []string{}},
		{
			name:         "extension activated by a BeforeAgent hook",
			header:       []string{otherExtensionURI},
			interceptors: []ExecuteInterceptor{activateFromBeforeAgent(otherExtensionURI)},
			want:         []string{otherExtensionURI},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			meta := map[string][]string{}
			if tc.header != nil {
				meta["X-A2A-Extensions"] = tc.header
			}
			ctx, callCtx := a2asrv.WithCallContext(t.Context(), a2asrv.NewRequestMeta(meta))
			runner := &fakeRunner{events: []*session.Event{textEvent("hi")}}
			queue := &firstWriteQueue{callCtx: callCtx}
			executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: runner.provider(), Stream: tc.stream, ExecuteInterceptors: tc.interceptors})

			if err := executor.Execute(ctx, newWrapperRequest(), queue); err != nil {
				t.Fatalf("Execute() error = %v, want nil", err)
			}

			if diff := cmp.Diff(tc.want, queue.atFirstWrite, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("ActivatedURIs() at first queue write mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.want, callCtx.Extensions().ActivatedURIs(), cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("ActivatedURIs() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: the legacy stream decides auth-required by the last function call; the new stream decides it by any
// call, or the legacy rule counts a credential call that is not long-running; StreamNew without the header is not
// treated as the new stream; the after-event hook adapter, the after-agent hook adapter or the after-execute
// callback adapter decides it by another rule than the stream that ran, or the hooks get another stream mode than
// the executor's.
func TestExecutor_Execute_CredentialRuleFollowsTheStream(t *testing.T) {
	credentialThenOther := functionCallEvent([]string{"c1", "c2"},
		&genai.FunctionCall{ID: "c1", Name: "adk_request_credential"},
		&genai.FunctionCall{ID: "c2", Name: "do_thing"},
	)
	testCases := []struct {
		name   string
		stream StreamMode
		header bool
		events []*session.Event
		want   string
	}{
		{
			name:   "legacy stream, one event with a credential call then another call",
			events: []*session.Event{credentialThenOther},
			want:   "status:auth-required:true",
		},
		{
			name:   "legacy stream, credential call then another call in two events",
			events: []*session.Event{longRunningCall("c1", "adk_request_credential"), longRunningCall("c2", "do_thing")},
			want:   "status:auth-required:true",
		},
		{
			name:   "legacy stream, another call then a credential call in two events",
			events: []*session.Event{longRunningCall("c1", "do_thing"), longRunningCall("c2", "adk_request_credential")},
			want:   "status:auth-required:true",
		},
		{
			name:   "legacy stream, another call only",
			events: []*session.Event{longRunningCall("c1", "do_thing")},
			want:   "status:input-required:true",
		},
		{
			name: "legacy stream, credential call that is not long-running",
			events: []*session.Event{functionCallEvent([]string{"c2"},
				&genai.FunctionCall{ID: "c1", Name: "adk_request_credential"},
				&genai.FunctionCall{ID: "c2", Name: "do_thing"},
			)},
			want: "status:input-required:true",
		},
		{
			name:   "new stream, one event with a credential call then another call",
			header: true,
			events: []*session.Event{credentialThenOther},
			want:   "status:input-required:true",
		},
		{
			name:   "new mode without the header, one event with a credential call then another call",
			stream: StreamNew,
			events: []*session.Event{credentialThenOther},
			want:   "status:input-required:true",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			if tc.header {
				ctx = withADKExtensionHeader(ctx)
			}
			runner := &fakeRunner{events: tc.events}

			got := execute(ctx, t, ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: runner.provider(), Stream: tc.stream}, newWrapperRequest())

			if last := describeLegacy(got[len(got)-1:]); last[0] != tc.want {
				t.Errorf("last queue event = %s, want %s; all events: %v", last[0], tc.want, describeLegacy(got))
			}
		})
	}

	afterAgentHook := func(config *ExecutorConfig, seen *[]a2a.TaskState) {
		config.ExecuteInterceptors = []ExecuteInterceptor{{
			AfterAgent: func(_ InterceptorContext, finalEvent *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				*seen = append(*seen, finalEvent.Status.State)
				return finalEvent, nil
			},
		}}
	}
	observers := []struct {
		name    string
		stream  StreamMode
		header  bool
		event   *session.Event
		observe func(config *ExecutorConfig, seen *[]a2a.TaskState)
		want    []a2a.TaskState
	}{
		{
			name:    "legacy stream, after agent hook sees the credential request",
			event:   credentialThenOther,
			observe: afterAgentHook,
			want:    []a2a.TaskState{a2a.TaskStateAuthRequired},
		},
		{
			name:  "legacy stream, after execute callback sees the credential request",
			event: credentialThenOther,
			observe: func(config *ExecutorConfig, seen *[]a2a.TaskState) {
				config.AfterExecuteCallback = func(_ ExecutorContext, finalEvent *a2a.TaskStatusUpdateEvent, _ error) error {
					*seen = append(*seen, finalEvent.Status.State)
					return nil
				}
			},
			want: []a2a.TaskState{a2a.TaskStateAuthRequired},
		},
		{
			name:    "legacy mode with the header, after agent hook sees the credential request",
			stream:  StreamLegacy,
			header:  true,
			event:   credentialThenOther,
			observe: afterAgentHook,
			want:    []a2a.TaskState{a2a.TaskStateAuthRequired},
		},
		{
			name: "legacy stream, after event hook sees no credential request from a call that is not long-running",
			event: functionCallEvent([]string{"c1"},
				&genai.FunctionCall{ID: "c1", Name: "ask"},
				&genai.FunctionCall{ID: "c2", Name: "adk_request_credential"},
			),
			observe: func(config *ExecutorConfig, seen *[]a2a.TaskState) {
				config.ExecuteInterceptors = []ExecuteInterceptor{{
					AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
						if update, ok := event.(*a2a.TaskStatusUpdateEvent); ok {
							*seen = append(*seen, update.Status.State)
						}
						return []a2a.Event{event}, nil
					},
				}}
			},
			want: []a2a.TaskState{a2a.TaskStateInputRequired},
		},
	}
	for _, obs := range observers {
		t.Run(obs.name, func(t *testing.T) {
			ctx := t.Context()
			if obs.header {
				ctx = withADKExtensionHeader(ctx)
			}
			runner := &fakeRunner{events: []*session.Event{obs.event}}
			config := ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: runner.provider(), Stream: obs.stream}
			var seen []a2a.TaskState
			obs.observe(&config, &seen)

			execute(ctx, t, config, newWrapperRequest())

			if diff := cmp.Diff(obs.want, seen); diff != "" {
				t.Errorf("states seen mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: the LegacyEventConverter adapter passes the v0.3 events on unconverted, turns a nil element into a
// non-nil one, or gives the converter another context than the execution's; or the wrapper writes an intermediate
// status update with Final set.
func TestExecutor_LegacyEventConverterAdaptsV03Events(t *testing.T) {
	testCases := []struct {
		name      string
		convert   func(task a2a.TaskInfo) []a2a.Event
		wantKinds []string
		wantTexts map[int][]string // queue event index to the text parts of its status message
	}{
		{
			name: "failed update",
			convert: func(task a2a.TaskInfo) []a2a.Event {
				failed := a2a.NewStatusUpdateEvent(task, a2a.TaskStateFailed, a2a.NewMessage(a2a.MessageRoleAgent, a2a.TextPart{Text: "from v03"}))
				failed.Final = true
				return []a2a.Event{failed}
			},
			wantKinds: []string{"task:submitted", "status:working:false", "status:working:false", "status:failed:true"},
			wantTexts: map[int][]string{2: {"from v03"}, 3: {"from v03"}},
		},
		{
			name: "nil element",
			convert: func(a2a.TaskInfo) []a2a.Event {
				return []a2a.Event{nil}
			},
			wantKinds: []string{"task:submitted", "status:working:false", "status:failed:true"},
			wantTexts: map[int][]string{2: {"event converter returned a nil event"}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			type seen struct {
				sessionID string
				taskID    a2a.TaskID
			}
			var got seen
			runner := &fakeRunner{events: []*session.Event{textEvent("hi")}}
			config := ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     runner.provider(),
				LegacyEventConverter: func(ctx InterceptorContext, _ *session.Event, _ GenAIPartConverter) ([]a2a.Event, error) {
					reqCtx := ctx.RequestContext()
					got = seen{sessionID: ctx.SessionID(), taskID: reqCtx.TaskID}
					return tc.convert(a2a.TaskInfo{TaskID: reqCtx.TaskID, ContextID: reqCtx.ContextID}), nil
				},
			}

			events := execute(t.Context(), t, config, newWrapperRequest())

			if diff := cmp.Diff(seen{sessionID: "ctx-1", taskID: "task-1"}, got, cmp.AllowUnexported(seen{})); diff != "" {
				t.Errorf("converter context mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantKinds, describeLegacy(events)); diff != "" {
				t.Fatalf("queue events mismatch (-want +got):\n%s", diff)
			}
			gotTexts := map[int][]string{}
			for i := range tc.wantTexts {
				gotTexts[i] = statusTexts(events[i].(*a2a.TaskStatusUpdateEvent))
			}
			if diff := cmp.Diff(tc.wantTexts, gotTexts); diff != "" {
				t.Errorf("status message texts by queue index mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: the LegacyEventConverter adapter does not pass ExecutorConfig.GenAIPartConverter to the v0.3 converter.
func TestExecutor_LegacyEventConverterReceivesV03PartConverter(t *testing.T) {
	var gotText string
	runner := &fakeRunner{events: []*session.Event{textEvent("hi")}}
	config := ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     runner.provider(),
		GenAIPartConverter: func(context.Context, *session.Event, *genai.Part) ([]a2a.Part, error) {
			return []a2a.Part{a2a.TextPart{Text: "from-config"}}, nil
		},
		LegacyEventConverter: func(ctx InterceptorContext, event *session.Event, partConverter GenAIPartConverter) ([]a2a.Event, error) {
			if partConverter != nil {
				parts, err := partConverter(ctx, event, genai.NewPartFromText("x"))
				if err != nil {
					return nil, err
				}
				gotText = parts[0].(a2a.TextPart).Text
			}
			return nil, nil
		},
	}

	execute(t.Context(), t, config, newWrapperRequest())

	if gotText != "from-config" {
		t.Errorf("converter's part converter result = %q, want %q", gotText, "from-config")
	}
}
