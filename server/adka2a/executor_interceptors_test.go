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
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

// Fails if: the before-agent adapter converts a nil result with toExecutorContext (nil dereference), or drops the
// hook's error.
func TestExecutor_V03BeforeAgentFailureReturnsError(t *testing.T) {
	hookErr := errors.New("hook boom")
	testCases := []struct {
		name    string
		hook    func(context.Context, *a2asrv.RequestContext) (*a2asrv.RequestContext, error)
		wantErr string
		wantIs  error
	}{
		{
			name: "error",
			hook: func(context.Context, *a2asrv.RequestContext) (*a2asrv.RequestContext, error) {
				return nil, hookErr
			},
			wantErr: "before agent interceptor 0: hook boom",
			wantIs:  hookErr,
		},
		{
			name: "nil request context",
			hook: func(context.Context, *a2asrv.RequestContext) (*a2asrv.RequestContext, error) {
				return nil, nil
			},
			wantErr: "before agent interceptor 0: returned a nil request context",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			runner := &fakeRunner{events: []*session.Event{textEvent("hello")}}
			config := ExecutorConfig{
				ExposeErrorDetails:  true,
				RunnerProvider:      runner.provider(),
				ExecuteInterceptors: []ExecuteInterceptor{{BeforeAgent: tc.hook}},
			}
			queue := &recordingQueue{}

			err := NewExecutor(config).Execute(t.Context(), newWrapperRequest(), queue)

			if err == nil || err.Error() != tc.wantErr {
				t.Fatalf("Execute() error = %v, want %q", err, tc.wantErr)
			}
			if tc.wantIs != nil && !errors.Is(err, tc.wantIs) {
				t.Errorf("errors.Is(%v, %v) = false, want true", err, tc.wantIs)
			}
			if len(queue.events) != 0 {
				t.Errorf("queue events = %v, want none", describeLegacy(queue.events))
			}
		})
	}
}

// Fails if: interceptorContextWrapper returns the request the caller passed instead of the one the before-agent
// hook returned, or does not convert RequestContext to the v0.3 form.
func TestExecutor_V03InterceptorContextHasTheReplacedV03Request(t *testing.T) {
	var gotTaskID a2a.TaskID
	var gotAppName string
	runner := &fakeRunner{}
	config := ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     runner.provider(),
		ExecuteInterceptors: []ExecuteInterceptor{{
			BeforeAgent: func(_ context.Context, reqCtx *a2asrv.RequestContext) (*a2asrv.RequestContext, error) {
				replaced := *reqCtx
				replaced.TaskID = "replaced"
				return &replaced, nil
			},
			AfterAgent: func(ctx InterceptorContext, finalEvent *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				gotTaskID, gotAppName = ctx.RequestContext().TaskID, ctx.AppName()
				return finalEvent, nil
			},
		}},
	}

	execute(t.Context(), t, config, newWrapperRequest())

	if gotTaskID != "replaced" || gotAppName != "test" {
		t.Errorf("after-agent hook saw (task %q, app %q), want (%q, %q)", gotTaskID, gotAppName, "replaced", "test")
	}
}

// Fails if: the after-event adapter skips nil elements of the v0.3 result, so the run completes.
func TestExecutor_V03AfterEventNilEventFailsTask(t *testing.T) {
	runner := &fakeRunner{events: []*session.Event{textEvent("hello")}}
	config := ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     runner.provider(),
		ExecuteInterceptors: []ExecuteInterceptor{{
			AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
				return []a2a.Event{nil}, nil
			},
		}},
	}

	events := execute(t.Context(), t, config, newWrapperRequest())

	want := []string{"task:submitted", "status:working:false", "status:failed:true"}
	if diff := cmp.Diff(want, describeLegacy(events)); diff != "" {
		t.Fatalf("queue events mismatch (-want +got):\n%s", diff)
	}
	failed := events[len(events)-1].(*a2a.TaskStatusUpdateEvent)
	var texts []string
	for _, part := range failed.Status.Message.Parts {
		if text, ok := part.(a2a.TextPart); ok {
			texts = append(texts, text.Text)
		}
	}
	if diff := cmp.Diff([]string{"after event interceptor returned a nil event"}, texts); diff != "" {
		t.Errorf("failed status texts mismatch (-want +got):\n%s", diff)
	}
}

// A v0.3 after-event or after-agent hook that returns an error fails the task with the error's text, as the v2
// executor does for its own hooks.
// Fails if: the after-event adapter drops the hook error (the event is dropped and the run completes); the
// after-agent adapter drops the hook error (the received completed update is published).
func TestExecutor_V03HookFailureFailsTask(t *testing.T) {
	testCases := []struct {
		name        string
		interceptor ExecuteInterceptor
	}{
		{
			name: "after event",
			interceptor: ExecuteInterceptor{
				AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
					return nil, errors.New("hook boom")
				},
			},
		},
		{
			name: "after agent",
			interceptor: ExecuteInterceptor{
				AfterAgent: func(InterceptorContext, *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
					return nil, errors.New("hook boom")
				},
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			runner := &fakeRunner{events: []*session.Event{textEvent("hello")}}
			config := ExecutorConfig{
				ExposeErrorDetails:  true,
				RunnerProvider:      runner.provider(),
				ExecuteInterceptors: []ExecuteInterceptor{tc.interceptor},
			}

			events := execute(t.Context(), t, config, newWrapperRequest())

			if len(events) == 0 {
				t.Fatal("queue events = none, want a failed final status update last")
			}
			last, ok := events[len(events)-1].(*a2a.TaskStatusUpdateEvent)
			if !ok || last.Status.State != a2a.TaskStateFailed || !last.Final {
				t.Fatalf("last queue event = %v, want status:failed:true", describeLegacy(events[len(events)-1:]))
			}
			var texts []string
			for _, part := range last.Status.Message.Parts {
				if text, ok := part.(a2a.TextPart); ok {
					texts = append(texts, text.Text)
				}
			}
			if diff := cmp.Diff([]string{"hook boom"}, texts); diff != "" {
				t.Errorf("failed status texts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

type failingV03ArtifactService struct {
	artifact.Service
	err error
}

func (s failingV03ArtifactService) Load(context.Context, *artifact.LoadRequest) (*artifact.LoadResponse, error) {
	return nil, s.err
}

// Fails if: adka2a.InterceptorContext omits ArtifactService(), v0.3 AfterEvent round-trips event through
// a2av0.ToV1Event -> toLegacyEvent (losing Final or failing on non-eligible events), mutates srcMeta in place,
// or fails to convert appended v2 artifact updates via a2av0.FromV1TaskArtifactUpdateEvent.
func TestExecutor_V03IncludeArtifactsInterceptor(t *testing.T) {
	it := NewIncludeArtifactsInA2AEventInterceptor()
	if out, err := it.AfterEvent(nil, &a2a.TaskStatusUpdateEvent{TaskID: wrapperTaskID, ContextID: wrapperContextID}, textEvent("x")); out != nil || err == nil {
		t.Fatalf("AfterEvent(nil, ...) = (%v, %v), want (nil, non-nil error)", out, err)
	}

	t.Run("attaches sorted artifacts on partial and final updates and preserves direct event", func(t *testing.T) {
		svc := artifact.InMemoryService()
		userID := "A2A_USER_" + wrapperContextID
		for _, item := range []struct{ name, text string }{{"b.txt", "beta"}, {"a.txt", "alpha"}} {
			if _, err := svc.Save(t.Context(), &artifact.SaveRequest{
				AppName:   "test",
				UserID:    userID,
				SessionID: wrapperContextID,
				FileName:  item.name,
				Part:      genai.NewPartFromText(item.text),
			}); err != nil {
				t.Fatalf("svc.Save(%q) error = %v", item.name, err)
			}
		}

		partialEv := &session.Event{
			Author:      "test",
			LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("hel", genai.RoleModel), Partial: true},
			Actions:     session.EventActions{ArtifactDelta: map[string]int64{"b.txt": 0, "a.txt": 0}},
		}
		finalEv := textEvent("hello")
		runner := &fakeRunner{events: []*session.Event{partialEv, finalEv}}

		var (
			gotCtxSvc      artifact.Service
			directChecked  bool
			directCheckErr error
		)
		config := ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider: func(context.Context, *a2asrv.RequestContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
				return RunnerConfig{
					AppName:         "test",
					Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
					SessionService:  session.InMemoryService(),
					ArtifactService: svc,
				}, runner, nil
			},
			ExecuteInterceptors: []ExecuteInterceptor{
				it,
				{
					AfterAgent: func(ctx InterceptorContext, finalEvent *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
						gotCtxSvc = ctx.ArtifactService()
						directChecked = true

						statusWithFinal := &a2a.TaskStatusUpdateEvent{
							TaskID:    wrapperTaskID,
							ContextID: wrapperContextID,
							Final:     true,
							Metadata:  map[string]any{"adk_partial": true, "keep": "v"},
							Status:    a2a.TaskStatus{State: a2a.TaskStateWorking},
						}
						directADKEv := &session.Event{Actions: session.EventActions{ArtifactDelta: map[string]int64{"a.txt": 0}}}
						out, err := it.AfterEvent(ctx, statusWithFinal, directADKEv)
						if err != nil {
							directCheckErr = err
							return finalEvent, nil
						}
						if len(out) != 2 || out[0] != statusWithFinal || !out[0].(*a2a.TaskStatusUpdateEvent).Final {
							t.Errorf("direct AfterEvent(statusWithFinal) out = %#v, want [statusWithFinal(Final=true), a.txt_0]", out)
						}
						if statusWithFinal.Metadata["adk_partial"] != true {
							t.Errorf("statusWithFinal.Metadata[adk_partial] = %v, want true (must not mutate caller metadata)", statusWithFinal.Metadata["adk_partial"])
						}
						if len(out) == 2 {
							au, ok := out[1].(*a2a.TaskArtifactUpdateEvent)
							if !ok || au.TaskID != wrapperTaskID || au.ContextID != wrapperContextID || au.Artifact.ID != "a.txt_0" || au.Artifact.Name != "a.txt" || au.Append || !au.LastChunk || au.Metadata["adk_partial"] != false || au.Metadata["keep"] != "v" {
								t.Errorf("direct attached artifact = %#v, want TaskID=%q, ContextID=%q, a.txt_0 with Append=false, LastChunk=true, adk_partial=false, keep=v", out[1], wrapperTaskID, wrapperContextID)
							}
						}

						// Ineligible events (message with nil part, nil interface, typed-nil status/artifact updates)
						// must return [event] without failing or panicking and without consuming deduplication on msgADKEv.
						msgWithNilPart := &a2a.Message{ID: "m1", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{nil}}
						msgADKEv := &session.Event{Actions: session.EventActions{ArtifactDelta: map[string]int64{"a.txt": 0}}}
						for _, ineligibleEv := range []a2a.Event{
							msgWithNilPart,
							nil,
							(*a2a.TaskStatusUpdateEvent)(nil),
							(*a2a.TaskArtifactUpdateEvent)(nil),
						} {
							ineligibleOut, err := it.AfterEvent(ctx, ineligibleEv, msgADKEv)
							if err != nil || len(ineligibleOut) != 1 || ineligibleOut[0] != ineligibleEv {
								t.Errorf("direct AfterEvent(%T) = (%v, %v), want ([%v], nil)", ineligibleEv, ineligibleOut, err, ineligibleEv)
							}
						}
						followOut, err := it.AfterEvent(ctx, &a2a.TaskStatusUpdateEvent{TaskID: wrapperTaskID, ContextID: wrapperContextID}, msgADKEv)
						if err != nil || len(followOut) != 2 {
							t.Errorf("follow-up AfterEvent after ineligible events = (%v, %v), want 2 events", followOut, err)
						}
						return finalEvent, nil
					},
				},
			},
		}

		// The interceptor's effect on artifact updates per event is a new-stream behavior; the header selects it.
		events := execute(withADKExtensionHeader(t.Context()), t, config, newWrapperRequest())
		if directCheckErr != nil {
			t.Fatalf("direct AfterEvent check error = %v", directCheckErr)
		}
		if !directChecked || gotCtxSvc != svc {
			t.Fatalf("AfterAgent saw (checked=%t, svc=%v), want (true, %v)", directChecked, gotCtxSvc, svc)
		}

		// Queue stream: task:submitted, status:working, primary-partial, a.txt_0, b.txt_0, primary-final, partial-reset, status:completed.
		wantKinds := []string{
			"task:submitted",
			"status:working:false",
			"artifact",
			"artifact",
			"artifact",
			"artifact",
			"artifact",
			"status:completed:true",
		}
		if diff := cmp.Diff(wantKinds, describeLegacy(events)); diff != "" {
			t.Fatalf("queue events mismatch (-want +got):\n%s", diff)
		}
		primaryPartial := events[2].(*a2a.TaskArtifactUpdateEvent)
		if primaryPartial.Metadata["adk_partial"] != true {
			t.Errorf("primary partial update Metadata[adk_partial] = %v, want true", primaryPartial.Metadata["adk_partial"])
		}
		att1, att2 := events[3].(*a2a.TaskArtifactUpdateEvent), events[4].(*a2a.TaskArtifactUpdateEvent)
		if att1.TaskID != wrapperTaskID || att1.ContextID != wrapperContextID || att1.Artifact.ID != "a.txt_0" || att1.Artifact.Name != "a.txt" || att1.Append || !att1.LastChunk || att1.Metadata["adk_partial"] != false {
			t.Errorf("attached[0] = %#v, want TaskID=%q, ContextID=%q, a.txt_0 with Append=false, LastChunk=true, adk_partial=false", att1, wrapperTaskID, wrapperContextID)
		}
		if att2.TaskID != wrapperTaskID || att2.ContextID != wrapperContextID || att2.Artifact.ID != "b.txt_0" || att2.Artifact.Name != "b.txt" || att2.Append || !att2.LastChunk || att2.Metadata["adk_partial"] != false {
			t.Errorf("attached[1] = %#v, want TaskID=%q, ContextID=%q, b.txt_0 with Append=false, LastChunk=true, adk_partial=false", att2, wrapperTaskID, wrapperContextID)
		}
	})

	t.Run("load error fails v0.3 task", func(t *testing.T) {
		ev := textEvent("hello")
		ev.Actions.ArtifactDelta = map[string]int64{"a.txt": 1}
		runner := &fakeRunner{events: []*session.Event{ev}}
		config := ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider: func(context.Context, *a2asrv.RequestContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
				return RunnerConfig{
					AppName:         "test",
					Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
					SessionService:  session.InMemoryService(),
					ArtifactService: failingV03ArtifactService{err: errors.New("disk offline")},
				}, runner, nil
			},
			ExecuteInterceptors: []ExecuteInterceptor{it},
		}

		events := execute(withADKExtensionHeader(t.Context()), t, config, newWrapperRequest())
		want := []string{"task:submitted", "status:working:false", "status:failed:true"}
		if diff := cmp.Diff(want, describeLegacy(events)); diff != "" {
			t.Fatalf("queue events mismatch (-want +got):\n%s", diff)
		}
	})
}
