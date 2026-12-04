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

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

// requestADKExtension returns ctx with a call context whose request lists ADKExtensionURI, so the executor runs
// its new stream under the default stream mode.
func requestADKExtension(ctx context.Context) context.Context {
	ctx, _ = a2asrv.NewCallContext(ctx, a2asrv.NewServiceParams(map[string][]string{a2a.SvcParamExtensions: {ADKExtensionURI}}))
	return ctx
}

// wantLegacyMeta is the invocation metadata of a legacy-stream event of a run under the default ids: the keys of
// wantInvocationMeta without ADKExtensionURI.
func wantLegacyMeta() map[string]any {
	return map[string]any{
		"adk_app_name":   hookAppName,
		"adk_user_id":    hookUserID,
		"adk_session_id": hookContextID,
	}
}

var (
	legacyTextStream = []string{"task:submitted", "status:working", "status:working", "artifact", "status:completed"}
	newTextStream    = []string{"task:submitted", "status:working", "artifact", "status:completed"}
)

// Fails if: StreamLegacy and StreamNew are swapped or StreamNew is ignored; the zero value ignores the request;
// the request is matched on the raw parameter value; an unknown mode runs a stream; the mode is checked after
// the BeforeAgent hooks or before the request check.
func TestExecute_StreamModeSelectsTheStream(t *testing.T) {
	const other = "https://example.com/other"
	testCases := []struct {
		name      string
		mode      StreamMode
		callCtx   bool
		requested []string
		want      []string
	}{
		{name: "zero value without the extension", callCtx: true, want: legacyTextStream},
		{name: "zero value with the extension", callCtx: true, requested: []string{ADKExtensionURI}, want: newTextStream},
		{name: "zero value with another extension", callCtx: true, requested: []string{other}, want: legacyTextStream},
		{name: "zero value with a comma-separated value", callCtx: true, requested: []string{other + "," + ADKExtensionURI}, want: newTextStream},
		{name: "legacy with the extension", mode: StreamLegacy, callCtx: true, requested: []string{ADKExtensionURI}, want: legacyTextStream},
		{name: "new without the extension", mode: StreamNew, callCtx: true, want: newTextStream},
		{name: "zero value without a call context", want: legacyTextStream},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(textEvent("hi"))
			executor := NewExecutor(ExecutorConfig{RunnerProvider: run.provider(), Stream: tc.mode})
			ctx := t.Context()
			if tc.callCtx {
				ctx, _ = a2asrv.NewCallContext(ctx, a2asrv.NewServiceParams(map[string][]string{a2a.SvcParamExtensions: tc.requested}))
			}

			res := collect(ctx, executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff(tc.want, describe(res.events)); diff != "" {
				t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("unknown mode", func(t *testing.T) {
		providerCalls, beforeAgentCalls := 0, 0
		provider := newScriptedRun(textEvent("hi")).provider()
		executor := NewExecutor(ExecutorConfig{
			Stream: StreamMode("bogus"),
			RunnerProvider: func(ctx context.Context, r *a2asrv.ExecutorContext, p *plugin.Plugin) (RunnerConfig, Runner, error) {
				providerCalls++
				return provider(ctx, r, p)
			},
			ExecuteInterceptors: []ExecuteInterceptor{{
				BeforeAgent: func(_ context.Context, r *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
					beforeAgentCalls++
					return r, nil
				},
			}},
		})
		ctx, callCtx := a2asrv.NewCallContext(t.Context(), a2asrv.NewServiceParams(map[string][]string{a2a.SvcParamExtensions: {ADKExtensionURI}}))

		res := collect(ctx, executor, newHookRequest())

		if len(res.errs) != 1 || res.errs[0].Error() != `unknown stream mode "bogus"` {
			t.Fatalf("Execute() errors = %v, want exactly [unknown stream mode \"bogus\"]", res.errs)
		}
		if len(res.events) != 0 {
			t.Errorf("Execute() events = %v, want none", describe(res.events))
		}
		if providerCalls != 0 || beforeAgentCalls != 0 {
			t.Errorf("RunnerProvider called %d times and BeforeAgent %d times, want 0 and 0", providerCalls, beforeAgentCalls)
		}
		if got := callCtx.Extensions().ActivatedURIs(); len(got) != 0 {
			t.Errorf("ActivatedURIs() = %v, want none", got)
		}
	})

	t.Run("unknown mode and no message", func(t *testing.T) {
		executor := NewExecutor(ExecutorConfig{RunnerProvider: newScriptedRun().provider(), Stream: StreamMode("bogus")})
		req := newHookRequest()
		req.Message = nil

		res := collect(t.Context(), executor, req)

		if len(res.errs) != 1 || res.errs[0].Error() != "message not provided" {
			t.Fatalf("Execute() errors = %v, want exactly [message not provided]", res.errs)
		}
		if len(res.events) != 0 {
			t.Errorf("Execute() events = %v, want none", describe(res.events))
		}
	})
}

// Fails if: the new stream does not activate a requested extension when the mode is StreamNew; the legacy stream
// activates it.
func TestExecute_ExtensionActivationFollowsStreamMode(t *testing.T) {
	const other = "https://example.com/other"
	testCases := []struct {
		name      string
		mode      StreamMode
		requested []string
		want      []string
	}{
		{name: "new with the extension", mode: StreamNew, requested: []string{ADKExtensionURI, other}, want: []string{ADKExtensionURI}},
		{name: "new without the extension", mode: StreamNew, requested: []string{other}, want: nil},
		{name: "legacy with the extension", mode: StreamLegacy, requested: []string{ADKExtensionURI}, want: nil},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			executor := NewExecutor(ExecutorConfig{RunnerProvider: newScriptedRun(textEvent("hi")).provider(), Stream: tc.mode})
			ctx, callCtx := a2asrv.NewCallContext(t.Context(), a2asrv.NewServiceParams(map[string][]string{a2a.SvcParamExtensions: tc.requested}))

			res := collect(ctx, executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff(tc.want, callCtx.Extensions().ActivatedURIs(), cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("ActivatedURIs() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: an event of the legacy stream, the Task included, carries ADKExtensionURI, whether it reaches the
// consumer directly, through the hooks or through AfterExecuteCallback.
func TestExecute_LegacyStreamCarriesNoExtensionKey(t *testing.T) {
	errEvent := &session.Event{Author: "test"}
	errEvent.ErrorCode, errEvent.ErrorMessage = "E", "boom"
	passThrough := ExecuteInterceptor{
		AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
			return []a2a.Event{event}, nil
		},
		AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
			return final, nil
		},
	}
	testCases := []struct {
		name     string
		events   []*session.Event
		failWith error
		cfg      ExecutorConfig
	}{
		{name: "text event", events: []*session.Event{textEvent("hi")}},
		{name: "credential request", events: []*session.Event{longRunningCall("c1", "adk_request_credential")}},
		{name: "error event", events: []*session.Event{errEvent}},
		{name: "runner error", failWith: errors.New("OOF")},
		{name: "interceptor hooks", events: []*session.Event{textEvent("hi")}, cfg: ExecutorConfig{ExecuteInterceptors: []ExecuteInterceptor{passThrough}}},
		{
			name:   "after execute callback",
			events: []*session.Event{textEvent("hi")},
			cfg: ExecutorConfig{AfterExecuteCallback: func(ExecutorContext, *a2a.TaskStatusUpdateEvent, error) error {
				return nil
			}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(tc.events...)
			run.failWith = tc.failWith
			cfg := tc.cfg
			cfg.RunnerProvider = run.provider()
			executor := NewExecutor(cfg)
			ctx, _ := a2asrv.NewCallContext(t.Context(), a2asrv.NewServiceParams(map[string][]string{}))

			res := collect(ctx, executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if len(res.events) < 2 {
				t.Fatalf("Execute() events = %v, want the submitted Task and more", describe(res.events))
			}
			for i, event := range res.events {
				if _, ok := event.Meta()[ADKExtensionURI]; ok {
					t.Errorf("event %d (%s) metadata holds ADKExtensionURI: %v", i, describe(res.events[i : i+1])[0], event.Meta())
				}
			}
		})
	}
}

// Fails if: Cancel writes ADKExtensionURI, or any metadata, on its canceled update.
func TestExecutor_Cancel_CanceledUpdateHasNoMetadata(t *testing.T) {
	executor := NewExecutor(ExecutorConfig{RunnerProvider: newScriptedRun().provider()})
	execCtx := &a2asrv.ExecutorContext{TaskID: "task-1", ContextID: "ctx-1"}

	var events []a2a.Event
	for event, err := range executor.Cancel(requestADKExtension(t.Context()), execCtx) {
		if err != nil {
			t.Fatalf("Cancel() error = %v", err)
		}
		events = append(events, event)
	}

	if len(events) != 1 {
		t.Fatalf("Cancel() events = %v, want exactly one", describe(events))
	}
	update, ok := events[0].(*a2a.TaskStatusUpdateEvent)
	if !ok {
		t.Fatalf("Cancel() event = %T, want *a2a.TaskStatusUpdateEvent", events[0])
	}
	if update.Status.State != a2a.TaskStateCanceled || update.TaskID != "task-1" || update.ContextID != "ctx-1" {
		t.Errorf("Cancel() update = state %v task %q context %q, want canceled task-1 ctx-1", update.Status.State, update.TaskID, update.ContextID)
	}
	if update.Status.Message != nil {
		t.Errorf("Cancel() update message = %v, want nil", update.Status.Message)
	}
	if update.Metadata != nil {
		t.Errorf("Cancel() update metadata = %v, want nil", update.Metadata)
	}
}
