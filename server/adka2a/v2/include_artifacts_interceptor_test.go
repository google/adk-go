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
	"fmt"
	"iter"
	"maps"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

type stubArtifactService struct {
	artifact.Service
	loadFn func(context.Context, *artifact.LoadRequest) (*artifact.LoadResponse, error)
}

func (s *stubArtifactService) Load(ctx context.Context, req *artifact.LoadRequest) (*artifact.LoadResponse, error) {
	if s.loadFn != nil {
		return s.loadFn(ctx, req)
	}
	return s.Service.Load(ctx, req)
}

func saveTestArtifact(t *testing.T, svc artifact.Service, appName, userID, sessionID, filename string, part *genai.Part) int64 {
	t.Helper()
	resp, err := svc.Save(t.Context(), &artifact.SaveRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
		FileName:  filename,
		Part:      part,
	})
	if err != nil {
		t.Fatalf("svc.Save(%q) error = %v", filename, err)
	}
	return resp.Version
}

// Fails if: toInternalRunnerConfig omits ArtifactService: cfg.ArtifactService, newInvocationMeta drops
// config.ArtifactService, or (*executorContext).ArtifactService() returns nil.
func TestExecutor_RunnerConfigForwardsArtifactServiceToInterceptorContext(t *testing.T) {
	testCases := []struct {
		name    string
		service artifact.Service
	}{
		{name: "configured service", service: artifact.InMemoryService()},
		{name: "nil service", service: nil},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ag, err := newEventReplayAgent([]*session.Event{textEvent("hello")}, nil)
			if err != nil {
				t.Fatalf("newEventReplayAgent() error = %v", err)
			}
			var (
				afterEventCalled bool
				afterAgentCalled bool
				afterEventSvc    artifact.Service
				afterAgentSvc    artifact.Service
			)
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerConfig: runner.Config{
					AppName:         "test-app",
					Agent:           ag,
					SessionService:  session.InMemoryService(),
					ArtifactService: tc.service,
				},
				ExecuteInterceptors: []ExecuteInterceptor{{
					AfterEvent: func(ctx InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
						afterEventCalled = true
						afterEventSvc = ctx.ArtifactService()
						return []a2a.Event{event}, nil
					},
					AfterAgent: func(ctx InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
						afterAgentCalled = true
						afterAgentSvc = ctx.ArtifactService()
						return final, nil
					},
				}},
			})

			res := collect(t.Context(), executor, newHookRequest())
			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if !afterEventCalled || !afterAgentCalled {
				t.Fatalf("hooks called = (afterEvent=%t, afterAgent=%t), want (true, true)", afterEventCalled, afterAgentCalled)
			}
			if afterEventSvc != tc.service {
				t.Errorf("AfterEvent ctx.ArtifactService() = %v, want %v", afterEventSvc, tc.service)
			}
			if afterAgentSvc != tc.service {
				t.Errorf("AfterAgent ctx.ArtifactService() = %v, want %v", afterAgentSvc, tc.service)
			}
		})
	}
}

// Fails if: ArtifactDelta filenames are not sorted ascending, *a2a.TaskStatusUpdateEvent is ignored,
// LoadRequest.Version loads v0/latest instead of 1, Artifact.ID omits "_<version>", Append is true,
// LastChunk is false, or TaskID/ContextID/Metadata is not copied.
func TestIncludeArtifactsInterceptor_AttachesSortedArtifactsOnArtifactAndStatusUpdates(t *testing.T) {
	const appName = "test-app"
	svc := artifact.InMemoryService()
	saveTestArtifact(t, svc, appName, hookUserID, hookContextID, "z.txt", genai.NewPartFromText("zeta"))
	saveTestArtifact(t, svc, appName, hookUserID, hookContextID, "a.txt", genai.NewPartFromText("alpha-v1"))
	saveTestArtifact(t, svc, appName, hookUserID, hookContextID, "a.txt", genai.NewPartFromText("alpha-v2"))
	saveTestArtifact(t, svc, appName, hookUserID, hookContextID, "a.txt", genai.NewPartFromText("alpha-v3"))
	saveTestArtifact(t, svc, appName, hookUserID, hookContextID, "m.bin", genai.NewPartFromBytes([]byte("mid"), "application/octet-stream"))

	type attachedSummary struct {
		ID        a2a.ArtifactID
		Name      string
		Text      string
		Raw       []byte
		MediaType string
		Append    bool
		LastChunk bool
		HasMeta   bool
		TaskID    a2a.TaskID
		ContextID string
		AppName   any
	}

	wantAttached := []attachedSummary{
		{
			ID:        "a.txt_1",
			Name:      "a.txt",
			Text:      "alpha-v2",
			Append:    false,
			LastChunk: true,
			HasMeta:   false,
			TaskID:    hookTaskID,
			ContextID: hookContextID,
			AppName:   appName,
		},
		{
			ID:        "m.bin_0",
			Name:      "m.bin",
			Raw:       []byte("mid"),
			MediaType: "application/octet-stream",
			Append:    false,
			LastChunk: true,
			HasMeta:   false,
			TaskID:    hookTaskID,
			ContextID: hookContextID,
			AppName:   appName,
		},
		{
			ID:        "z.txt_0",
			Name:      "z.txt",
			Text:      "zeta",
			Append:    false,
			LastChunk: true,
			HasMeta:   false,
			TaskID:    hookTaskID,
			ContextID: hookContextID,
			AppName:   appName,
		},
	}

	testCases := []struct {
		name           string
		event          *session.Event
		useUpdates     bool
		wantEventKinds []string
		attachedStart  int
	}{
		{
			name: "task artifact update",
			event: func() *session.Event {
				ev := textEvent("primary")
				ev.Actions.ArtifactDelta = map[string]int64{"z.txt": 0, "a.txt": 1, "m.bin": 0}
				return ev
			}(),
			useUpdates:     false,
			wantEventKinds: []string{"task:submitted", "status:working", "artifact", "artifact", "artifact", "artifact", "status:completed"},
			attachedStart:  3,
		},
		{
			name: "task status update",
			event: &session.Event{
				Author:  "test",
				Actions: session.EventActions{ArtifactDelta: map[string]int64{"z.txt": 0, "a.txt": 1, "m.bin": 0}},
			},
			useUpdates:     true,
			wantEventKinds: []string{"task:submitted", "status:working", "status:working", "artifact", "artifact", "artifact", "status:completed"},
			attachedStart:  3,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(tc.event)
			cfg := ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
					return RunnerConfig{
						AppName:         appName,
						Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
						SessionService:  run.sessions,
						ArtifactService: svc,
					}, &testRunner{runFunc: run.run}, nil
				},
				ExecuteInterceptors: []ExecuteInterceptor{NewIncludeArtifactsInA2AEventInterceptor()},
			}
			if tc.useUpdates {
				cfg.ADKEventConverterProvider = func(_ context.Context, task a2a.TaskInfo, pc GenAIPartConverter) (ADKEventConverter, error) {
					artifacts := make(map[string]a2a.ArtifactID)
					return func(ctx context.Context, ev *session.Event) ([]a2a.Event, error) {
						return EventToA2AEvents(ctx, ev, artifacts, task, pc)
					}, nil
				}
			}

			res := collect(requestADKExtension(t.Context()), NewExecutor(cfg), newHookRequest())
			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff(tc.wantEventKinds, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}

			var gotAttached []attachedSummary
			for _, raw := range res.events[tc.attachedStart : tc.attachedStart+3] {
				au := raw.(*a2a.TaskArtifactUpdateEvent)
				if len(au.Artifact.Parts) != 1 {
					t.Fatalf("attached artifact %q parts len = %d, want 1", au.Artifact.ID, len(au.Artifact.Parts))
				}
				p := au.Artifact.Parts[0]
				gotAttached = append(gotAttached, attachedSummary{
					ID:        au.Artifact.ID,
					Name:      au.Artifact.Name,
					Text:      p.Text(),
					Raw:       p.Raw(),
					MediaType: p.MediaType,
					Append:    au.Append,
					LastChunk: au.LastChunk,
					HasMeta:   au.Artifact.Metadata != nil,
					TaskID:    au.TaskID,
					ContextID: au.ContextID,
					AppName:   au.Metadata[ToA2AMetaKey("app_name")],
				})
			}
			if diff := cmp.Diff(wantAttached, gotAttached); diff != "" {
				t.Errorf("attached artifacts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: a delta entry of 0 is skipped instead of loaded, fs.ErrNotExist (a missing artifact or version, or a
// negative version) fails the task instead of skipping, resp == nil || resp.Part == nil
// or a2aPart == nil panics or emits an empty artifact, or an empty appended slice fails to return [event].
func TestIncludeArtifactsInterceptor_SkipsNonPositiveMissingNilAndDroppedEntries(t *testing.T) {
	base := artifact.InMemoryService()
	saveTestArtifact(t, base, hookAppName, hookUserID, hookContextID, "doc.txt", genai.NewPartFromText("saved-v1"))
	saveTestArtifact(t, base, hookAppName, hookUserID, hookContextID, "ok.txt", genai.NewPartFromText("kept"))

	svc := &stubArtifactService{
		Service: base,
		loadFn: func(ctx context.Context, req *artifact.LoadRequest) (*artifact.LoadResponse, error) {
			switch req.FileName {
			case "nil_resp.txt":
				return nil, nil
			case "nil_part.txt":
				return &artifact.LoadResponse{Part: nil}, nil
			case "nil_blob.png":
				return &artifact.LoadResponse{Part: &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: nil}}}, nil
			default:
				return base.Load(ctx, req)
			}
		},
	}

	testCases := []struct {
		name        string
		service     artifact.Service
		delta       map[string]int64
		wantAppends []string
	}{
		{
			name:        "nil artifact service",
			service:     nil,
			delta:       map[string]int64{"ok.txt": 1},
			wantAppends: nil,
		},
		{
			name:        "empty artifact delta",
			service:     svc,
			delta:       nil,
			wantAppends: nil,
		},
		{
			name:    "mixed skipped and kept entries",
			service: svc,
			delta: map[string]int64{
				"doc.txt":      0,
				"neg.txt":      -1,
				"missing.txt":  1,
				"nil_resp.txt": 1,
				"nil_part.txt": 1,
				"nil_blob.png": 1,
				"ok.txt":       0,
			},
			wantAppends: []string{"doc.txt_0:saved-v1", "ok.txt_0:kept"},
		},
		{
			name:    "all entries skipped",
			service: svc,
			delta: map[string]int64{
				"neg.txt":      -1,
				"missing.txt":  1,
				"nil_resp.txt": 1,
				"nil_part.txt": 1,
				"nil_blob.png": 1,
			},
			wantAppends: nil,
		},
		{
			name:        "missing version of existing artifact",
			service:     svc,
			delta:       map[string]int64{"doc.txt": 99},
			wantAppends: nil,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ev := textEvent("primary")
			ev.Actions.ArtifactDelta = tc.delta
			run := newScriptedRun(ev)
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
					return RunnerConfig{
						AppName:         hookAppName,
						Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
						SessionService:  run.sessions,
						ArtifactService: tc.service,
					}, &testRunner{runFunc: run.run}, nil
				},
				ExecuteInterceptors: []ExecuteInterceptor{NewIncludeArtifactsInA2AEventInterceptor()},
			})

			res := collect(requestADKExtension(t.Context()), executor, newHookRequest())
			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}

			var gotAppends []string
			for _, raw := range res.events {
				au, ok := raw.(*a2a.TaskArtifactUpdateEvent)
				if !ok || au.Artifact.Name == "" {
					continue
				}
				gotAppends = append(gotAppends, fmt.Sprintf("%s:%s", au.Artifact.ID, au.Artifact.Parts[0].Text()))
			}
			if diff := cmp.Diff(tc.wantAppends, gotAppends); diff != "" {
				t.Errorf("appended artifacts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: a delta entry of 0 is skipped instead of loaded, version 0 is loaded as the latest version
// (LoadRequest.Version nil), or Artifact.ID names another version than the delta's.
func TestIncludeArtifactsInterceptor_DeltaVersionZeroLoadsFirstVersion(t *testing.T) {
	svc := artifact.InMemoryService()
	saveTestArtifact(t, svc, hookAppName, hookUserID, hookContextID, "a.txt", genai.NewPartFromText("first"))
	saveTestArtifact(t, svc, hookAppName, hookUserID, hookContextID, "a.txt", genai.NewPartFromText("second"))
	ev := textEvent("primary")
	ev.Actions.ArtifactDelta = map[string]int64{"a.txt": 0}
	run := newScriptedRun(ev)
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
			return RunnerConfig{
				AppName:         hookAppName,
				Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
				SessionService:  run.sessions,
				ArtifactService: svc,
			}, &testRunner{runFunc: run.run}, nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{NewIncludeArtifactsInA2AEventInterceptor()},
	})

	res := collect(t.Context(), executor, newHookRequest())

	if len(res.errs) != 0 {
		t.Fatalf("Execute() errors = %v, want none", res.errs)
	}
	var gotAppends []string
	for _, raw := range res.events {
		au, ok := raw.(*a2a.TaskArtifactUpdateEvent)
		if !ok || au.Artifact.Name == "" {
			continue
		}
		gotAppends = append(gotAppends, fmt.Sprintf("%s:%s", au.Artifact.ID, au.Artifact.Parts[0].Text()))
	}
	if diff := cmp.Diff([]string{"a.txt_0:first"}, gotAppends); diff != "" {
		t.Errorf("appended artifacts mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: deduplication marks adkEvent before checking event eligibility/non-nil, typed-nil update pointers
// panic on TaskInfo(), or ctx == nil panics.
func TestIncludeArtifactsInterceptor_IgnoresIneligibleEventsWithoutConsumingDeduplication(t *testing.T) {
	it := NewIncludeArtifactsInA2AEventInterceptor()
	adkEv := textEvent("body")
	adkEv.Actions.ArtifactDelta = map[string]int64{"note.txt": 0}

	if out, err := it.AfterEvent(nil, ixWorking("w"), adkEv); out != nil || err == nil {
		t.Fatalf("AfterEvent(nil, ...) = (%v, %v), want (nil, non-nil error)", out, err)
	}

	svc := artifact.InMemoryService()
	saveTestArtifact(t, svc, hookAppName, hookUserID, hookContextID, "note.txt", genai.NewPartFromText("hello"))

	ag, err := newEventReplayAgent(nil, nil)
	if err != nil {
		t.Fatalf("newEventReplayAgent() error = %v", err)
	}
	var hookChecked bool
	hookExecutor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerConfig: runner.Config{
			AppName:         hookAppName,
			Agent:           ag,
			SessionService:  session.InMemoryService(),
			ArtifactService: svc,
		},
		ExecuteInterceptors: []ExecuteInterceptor{{
			AfterAgent: func(ctx InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				hookChecked = true
				ineligible := []struct {
					name  string
					event a2a.Event
					adk   *session.Event
				}{
					{name: "nil interface", event: nil, adk: adkEv},
					{name: "typed nil status update", event: (*a2a.TaskStatusUpdateEvent)(nil), adk: adkEv},
					{name: "typed nil artifact update", event: (*a2a.TaskArtifactUpdateEvent)(nil), adk: adkEv},
					{name: "message event", event: a2a.NewMessageForTask(a2a.MessageRoleAgent, hookTask, a2a.NewTextPart("m")), adk: adkEv},
					{name: "task event", event: a2a.NewSubmittedTask(hookTask, nil), adk: adkEv},
					{name: "nil adk event", event: ixWorking("w"), adk: nil},
				}

				for _, tc := range ineligible {
					out, err := it.AfterEvent(ctx, tc.event, tc.adk)
					if err != nil || len(out) != 1 || out[0] != tc.event {
						t.Fatalf("%s: AfterEvent() = (%v, %v), want ([%v], nil)", tc.name, out, err, tc.event)
					}
				}

				out, err := it.AfterEvent(ctx, ixWorking("ok"), adkEv)
				if err != nil || len(out) != 2 {
					t.Fatalf("eligible AfterEvent after ineligible calls = (%v, %v), want 2 events", out, err)
				}
				attached, ok := out[1].(*a2a.TaskArtifactUpdateEvent)
				if !ok || attached.Artifact.ID != "note.txt_0" || ixText(attached) != "hello" {
					t.Errorf("attached artifact after ineligible calls = %#v, want note.txt_0 with %q", out[1], "hello")
				}
				return final, nil
			},
		}},
	})
	hookRes := collect(requestADKExtension(t.Context()), hookExecutor, newHookRequest())
	if len(hookRes.errs) != 0 {
		t.Fatalf("hook Execute() errors = %v, want none", hookRes.errs)
	}
	if !hookChecked {
		t.Fatal("AfterAgent hook was not called")
	}

	// Upstream fan-out [messageEvent, statusUpdate] in Executor.Execute must still attach "note.txt_0" on statusUpdate.
	fanOutEvent := textEvent("body")
	fanOutEvent.Actions.ArtifactDelta = map[string]int64{"note.txt": 0}
	run := newScriptedRun(fanOutEvent)
	msgEv := a2a.NewMessageForTask(a2a.MessageRoleAgent, hookTask, a2a.NewTextPart("notice"))
	statusEv := ixWorking("progress")
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
			return RunnerConfig{
				AppName:         hookAppName,
				Agent:           ag,
				SessionService:  run.sessions,
				ArtifactService: svc,
			}, &testRunner{runFunc: run.run}, nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{
			{
				AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
					return []a2a.Event{msgEv, statusEv}, nil
				},
			},
			it,
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())
	if len(res.errs) != 0 {
		t.Fatalf("Execute() errors = %v, want none", res.errs)
	}
	wantKinds := []string{"task:submitted", "status:working", "*a2a.Message", "status:working", "artifact", "status:completed"}
	if diff := cmp.Diff(wantKinds, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	attached := res.events[4].(*a2a.TaskArtifactUpdateEvent)
	if attached.Artifact.ID != "note.txt_0" || ixText(attached) != "hello" {
		t.Errorf("attached artifact = (%q, %q), want (%q, %q)", attached.Artifact.ID, ixText(attached), "note.txt_0", "hello")
	}
}

// Fails if: non-ErrNotExist Load errors or ToA2APart errors are swallowed, fmt.Errorf uses %v instead of %w
// (breaking isCancellation), or events from the failing chain are yielded before returning the error.
func TestIncludeArtifactsInterceptor_ErrorAndCancellationPropagation(t *testing.T) {
	t.Run("load error fails task", func(t *testing.T) {
		svc := &stubArtifactService{
			loadFn: func(context.Context, *artifact.LoadRequest) (*artifact.LoadResponse, error) {
				return nil, errors.New("storage offline")
			},
		}
		ev := textEvent("primary")
		ev.Actions.ArtifactDelta = map[string]int64{"doc.txt": 1}
		run := newScriptedRun(ev)
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
				return RunnerConfig{
					AppName:         hookAppName,
					Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
					SessionService:  run.sessions,
					ArtifactService: svc,
				}, &testRunner{runFunc: run.run}, nil
			},
			ExecuteInterceptors: []ExecuteInterceptor{NewIncludeArtifactsInA2AEventInterceptor()},
		})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())
		if len(res.errs) != 0 {
			t.Fatalf("Execute() errors = %v, want none", res.errs)
		}
		if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:failed"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if got := ixText(lastStatus(t, res.events)); got != "load artifact: storage offline" {
			t.Errorf("failed status text = %q, want %q", got, "load artifact: storage offline")
		}
	})

	t.Run("part conversion error fails task", func(t *testing.T) {
		svc := &stubArtifactService{
			loadFn: func(context.Context, *artifact.LoadRequest) (*artifact.LoadResponse, error) {
				return &artifact.LoadResponse{
					Part: &genai.Part{
						InlineData: &genai.Blob{
							MIMEType: "text/plain",
							Data:     []byte("<a2a_datapart_json>{bad</a2a_datapart_json>"),
						},
					},
				}, nil
			},
		}
		ev := textEvent("primary")
		ev.Actions.ArtifactDelta = map[string]int64{"bad.json": 1}
		run := newScriptedRun(ev)
		var gotExecErr error
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
				return RunnerConfig{
					AppName:         hookAppName,
					Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
					SessionService:  run.sessions,
					ArtifactService: svc,
				}, &testRunner{runFunc: run.run}, nil
			},
			AfterExecuteCallback: func(_ ExecutorContext, _ *a2a.TaskStatusUpdateEvent, err error) error {
				gotExecErr = err
				return nil
			},
			ExecuteInterceptors: []ExecuteInterceptor{NewIncludeArtifactsInA2AEventInterceptor()},
		})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())
		if len(res.errs) != 0 {
			t.Fatalf("Execute() errors = %v, want none", res.errs)
		}
		if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:failed"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if got := ixText(lastStatus(t, res.events)); !strings.HasPrefix(got, "convert artifact part:") {
			t.Errorf("failed status text = %q, want prefix %q", got, "convert artifact part:")
		}
		if _, ok := errors.AsType[*json.SyntaxError](gotExecErr); !ok {
			t.Errorf("AfterExecuteCallback error = %v, want *json.SyntaxError in chain", gotExecErr)
		}
	})

	t.Run("cancellation error yields without failed status", func(t *testing.T) {
		svc := &stubArtifactService{
			loadFn: func(context.Context, *artifact.LoadRequest) (*artifact.LoadResponse, error) {
				return nil, context.Canceled
			},
		}
		ev := textEvent("primary")
		ev.Actions.ArtifactDelta = map[string]int64{"doc.txt": 1}
		run := newScriptedRun(ev)
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
				return RunnerConfig{
					AppName:         hookAppName,
					Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
					SessionService:  run.sessions,
					ArtifactService: svc,
				}, &testRunner{runFunc: run.run}, nil
			},
			ExecuteInterceptors: []ExecuteInterceptor{NewIncludeArtifactsInA2AEventInterceptor()},
		})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())
		if diff := cmp.Diff([]string{"task:submitted", "status:working"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if len(res.errs) != 1 || !errors.Is(res.errs[0], context.Canceled) {
			t.Errorf("Execute() errors = %v, want 1 error wrapping context.Canceled", res.errs)
		}
	})
}

// Regression test for A2A-CSI-FB-1: AfterEvent never mutates adkEvent.Actions.ArtifactDelta and deduplicates per
// adkEvent pointer within one execution while processing the same pointer fresh in a second execution.
// Fails if: AfterEvent mutates adkEvent.Actions.ArtifactDelta, omits per-adkEvent deduplication, marks processed
// only after a non-empty appended slice, or stores deduplication state per-interceptor across executions.
func TestIncludeArtifactsInterceptor_PreservesArtifactDeltaAndDeduplicatesPerExecution(t *testing.T) {
	testCases := []struct {
		name          string
		saveArtifact  bool
		wantRunEvents []string
	}{
		{
			name:          "existing artifact",
			saveArtifact:  true,
			wantRunEvents: []string{"task:submitted", "status:working", "status:working", "artifact", "status:working", "status:completed"},
		},
		{
			name:          "missing artifact",
			saveArtifact:  false,
			wantRunEvents: []string{"task:submitted", "status:working", "status:working", "status:working", "status:completed"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			base := artifact.InMemoryService()
			if tc.saveArtifact {
				saveTestArtifact(t, base, hookAppName, hookUserID, hookContextID, "a.txt", genai.NewPartFromText("saved-a"))
			}
			var loadCalls atomic.Int32
			svc := &stubArtifactService{
				Service: base,
				loadFn: func(ctx context.Context, req *artifact.LoadRequest) (*artifact.LoadResponse, error) {
					loadCalls.Add(1)
					return base.Load(ctx, req)
				},
			}

			sharedEvent := textEvent("hello")
			sharedEvent.Actions.ArtifactDelta = map[string]int64{"a.txt": 0}
			run := newScriptedRun(sharedEvent)

			var downstreamDeltas []map[string]int64
			it := NewIncludeArtifactsInA2AEventInterceptor()
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
					return RunnerConfig{
						AppName:         hookAppName,
						Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
						SessionService:  run.sessions,
						ArtifactService: svc,
					}, &testRunner{runFunc: run.run}, nil
				},
				ADKEventConverterProvider: func(context.Context, a2a.TaskInfo, GenAIPartConverter) (ADKEventConverter, error) {
					return func(context.Context, *session.Event) ([]a2a.Event, error) {
						return []a2a.Event{ixWorking("s1"), ixWorking("s2")}, nil
					}, nil
				},
				ExecuteInterceptors: []ExecuteInterceptor{
					it,
					{
						AfterEvent: func(_ InterceptorContext, event a2a.Event, adkEvent *session.Event) ([]a2a.Event, error) {
							downstreamDeltas = append(downstreamDeltas, maps.Clone(adkEvent.Actions.ArtifactDelta))
							return []a2a.Event{event}, nil
						},
					},
				},
			})

			wantDelta := map[string]int64{"a.txt": 0}

			// Execution 1: converter emits [s1, s2] from sharedEvent; Load runs once.
			res1 := collect(requestADKExtension(t.Context()), executor, newHookRequest())
			if len(res1.errs) != 0 {
				t.Fatalf("execution 1 errors = %v, want none", res1.errs)
			}
			if diff := cmp.Diff(tc.wantRunEvents, describe(res1.events)); diff != "" {
				t.Fatalf("execution 1 events mismatch (-want +got):\n%s", diff)
			}
			if got := loadCalls.Load(); got != 1 {
				t.Errorf("execution 1 loadCalls = %d, want 1", got)
			}
			for i, gotDelta := range downstreamDeltas {
				if diff := cmp.Diff(wantDelta, gotDelta); diff != "" {
					t.Errorf("downstream hook call %d delta mismatch (-want +got):\n%s", i, diff)
				}
			}
			if diff := cmp.Diff(wantDelta, sharedEvent.Actions.ArtifactDelta); diff != "" {
				t.Errorf("caller sharedEvent.Actions.ArtifactDelta mismatch (-want +got):\n%s", diff)
			}

			// Execution 2 on the same Executor and interceptor with the same sharedEvent pointer: processes fresh.
			req2 := &a2asrv.ExecutorContext{
				TaskID:    "task-2",
				ContextID: hookContextID,
				Message:   a2a.NewMessageForTask(a2a.MessageRoleUser, a2a.TaskInfo{TaskID: "task-2", ContextID: hookContextID}, a2a.NewTextPart("hi again")),
			}
			res2 := collect(requestADKExtension(t.Context()), executor, req2)
			if len(res2.errs) != 0 {
				t.Fatalf("execution 2 errors = %v, want none", res2.errs)
			}
			if diff := cmp.Diff(tc.wantRunEvents, describe(res2.events)); diff != "" {
				t.Fatalf("execution 2 events mismatch (-want +got):\n%s", diff)
			}
			if got := loadCalls.Load(); got != 2 {
				t.Errorf("execution 2 loadCalls = %d, want 2", got)
			}
		})
	}
}

// Concurrency regression test for A2A-CSI-FB-1: 16 concurrent Execute calls share one Executor and one
// NewIncludeArtifactsInA2AEventInterceptor instance safely under -race.
// Fails if: interceptor state races across concurrent executions or cross-contaminates session IDs / deduplication state.
func TestIncludeArtifactsInterceptor_ConcurrentExecutionsShareInterceptor(t *testing.T) {
	const workers = 16
	svc := artifact.InMemoryService()
	for i := range workers {
		ctxID := fmt.Sprintf("ctx-%d", i)
		userID := "A2A_USER_" + ctxID
		saveTestArtifact(t, svc, hookAppName, userID, ctxID, "out.txt", genai.NewPartFromText(fmt.Sprintf("payload-%d", i)))
	}

	ag, err := agent.New(agent.Config{
		Name: "test",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := textEvent("primary")
				ev.Actions.ArtifactDelta = map[string]int64{"out.txt": 0}
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerConfig: runner.Config{
			AppName:         hookAppName,
			Agent:           ag,
			SessionService:  session.InMemoryService(),
			ArtifactService: svc,
		},
		ExecuteInterceptors: []ExecuteInterceptor{NewIncludeArtifactsInA2AEventInterceptor()},
	})

	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for i := range workers {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			ctxID := fmt.Sprintf("ctx-%d", idx)
			taskID := a2a.TaskID(fmt.Sprintf("task-%d", idx))
			info := a2a.TaskInfo{TaskID: taskID, ContextID: ctxID}
			req := &a2asrv.ExecutorContext{
				TaskID:    taskID,
				ContextID: ctxID,
				Message:   a2a.NewMessageForTask(a2a.MessageRoleUser, info, a2a.NewTextPart("go")),
			}
			res := collect(requestADKExtension(t.Context()), executor, req)
			if len(res.errs) != 0 {
				errs <- fmt.Errorf("worker %d Execute() errors = %v", idx, res.errs)
				return
			}
			wantPayload := fmt.Sprintf("payload-%d", idx)
			var found bool
			for _, raw := range res.events {
				au, ok := raw.(*a2a.TaskArtifactUpdateEvent)
				if !ok || au.Artifact.ID != "out.txt_0" {
					continue
				}
				found = true
				if got := ixText(au); got != wantPayload {
					errs <- fmt.Errorf("worker %d attached text = %q, want %q", idx, got, wantPayload)
					return
				}
			}
			if !found {
				errs <- fmt.Errorf("worker %d did not receive out.txt_0", idx)
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}

// Pins A2A-CSI-PF-1: NewIncludeArtifactsInA2AEventInterceptor converts loaded artifact parts with default ToA2APart
// even when ExecutorConfig.GenAIPartConverter is set.
// Fails if: NewIncludeArtifactsInA2AEventInterceptor invokes ExecutorConfig.GenAIPartConverter instead of ToA2APart.
func TestIncludeArtifactsInterceptor_BypassesCustomGenAIPartConverter(t *testing.T) {
	svc := artifact.InMemoryService()
	saveTestArtifact(t, svc, hookAppName, hookUserID, hookContextID, "report.txt", genai.NewPartFromText("raw artifact"))

	ev := textEvent("body")
	ev.Actions.ArtifactDelta = map[string]int64{"report.txt": 0}
	run := newScriptedRun(ev)

	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
			return RunnerConfig{
				AppName:         hookAppName,
				Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
				SessionService:  run.sessions,
				ArtifactService: svc,
			}, &testRunner{runFunc: run.run}, nil
		},
		GenAIPartConverter: func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			if part != nil && part.Text != "" {
				return []*a2a.Part{a2a.NewTextPart("CUSTOM:" + part.Text)}, nil
			}
			return ToA2AParts([]*genai.Part{part}, nil)
		},
		ExecuteInterceptors: []ExecuteInterceptor{NewIncludeArtifactsInA2AEventInterceptor()},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())
	if len(res.errs) != 0 {
		t.Fatalf("Execute() errors = %v, want none", res.errs)
	}
	if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "artifact", "status:completed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	primary, attached := res.events[2].(*a2a.TaskArtifactUpdateEvent), res.events[3].(*a2a.TaskArtifactUpdateEvent)
	if got := ixText(primary); got != "CUSTOM:body" {
		t.Errorf("primary artifact text = %q, want %q", got, "CUSTOM:body")
	}
	if attached.Artifact.ID != "report.txt_0" || ixText(attached) != "raw artifact" {
		t.Errorf("attached artifact = (%q, %q), want (%q, %q)", attached.Artifact.ID, ixText(attached), "report.txt_0", "raw artifact")
	}
}

// Fails if: AfterEvent loads artifacts using the default unauthenticated user ID or raw
// reqCtx.ContextID instead of InterceptorContext.UserID() and resolved SessionID().
func TestIncludeArtifactsInterceptor_LoadsUsingResolvedUserAndSessionIDs(t *testing.T) {
	const customUserID = "alice"
	svc := artifact.InMemoryService()
	var resolvedUserID, resolvedSessionID string

	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
			tr := &testRunner{
				runFunc: func(ctx context.Context, userID, sessionID string, _ *genai.Content, _ agent.RunConfig) iter.Seq2[*session.Event, error] {
					resolvedUserID = userID
					resolvedSessionID = sessionID
					return func(yield func(*session.Event, error) bool) {
						resp, err := svc.Save(ctx, &artifact.SaveRequest{
							AppName:   hookAppName,
							UserID:    userID,
							SessionID: sessionID,
							FileName:  "resolved.txt",
							Part:      genai.NewPartFromText("alice-payload"),
						})
						if err != nil {
							yield(nil, err)
							return
						}
						ev := textEvent("primary")
						ev.Actions.ArtifactDelta = map[string]int64{"resolved.txt": resp.Version}
						yield(ev, nil)
					}
				},
			}
			return RunnerConfig{
				AppName:         hookAppName,
				Agent:           utils.Must(agent.New(agent.Config{Name: "test"})),
				SessionService:  session.InMemoryService(),
				ArtifactService: svc,
			}, tr, nil
		},
		RequestConverter: func(ctx context.Context, execCtx *a2asrv.ExecutorContext, partConverter A2APartConverter) (RunRequest, error) {
			req, err := DefaultRequestConverter(agent.RunConfig{})(ctx, execCtx, partConverter)
			if err != nil {
				return RunRequest{}, err
			}
			req.UserID = customUserID
			req.SessionID = ""
			return req, nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{NewIncludeArtifactsInA2AEventInterceptor()},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())
	if len(res.errs) != 0 {
		t.Fatalf("Execute() errors = %v, want none", res.errs)
	}
	if resolvedUserID != customUserID {
		t.Fatalf("Runner.Run userID = %q, want %q", resolvedUserID, customUserID)
	}
	if resolvedSessionID == "" || resolvedSessionID == hookContextID {
		t.Fatalf("Runner.Run sessionID = %q, want non-empty ID distinct from %q", resolvedSessionID, hookContextID)
	}
	if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "artifact", "status:completed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	attached := res.events[3].(*a2a.TaskArtifactUpdateEvent)
	if attached.Artifact.ID != "resolved.txt_0" || ixText(attached) != "alice-payload" {
		t.Errorf("attached artifact = (%q, %q), want (%q, %q)", attached.Artifact.ID, ixText(attached), "resolved.txt_0", "alice-payload")
	}
}
