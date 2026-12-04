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
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// textEventWithIDs is a text event with the given identity.
func textEventWithIDs(id, invocationID, author, text string) *session.Event {
	return &session.Event{ID: id, InvocationID: invocationID, Author: author, LLMResponse: modelResponseFromParts(genai.NewPartFromText(text))}
}

// textsOf returns the text of the text parts of msg, in order, skipping other parts.
func textsOf(msg *a2a.Message) []string {
	if msg == nil {
		return nil
	}
	var texts []string
	for _, part := range msg.Parts {
		if text, ok := part.Content.(a2a.Text); ok {
			texts = append(texts, string(text))
		}
	}
	return texts
}

// artifactUpdates returns the artifact updates among events.
func artifactUpdates(events []a2a.Event) []*a2a.TaskArtifactUpdateEvent {
	var out []*a2a.TaskArtifactUpdateEvent
	for _, event := range events {
		if v, ok := event.(*a2a.TaskArtifactUpdateEvent); ok {
			out = append(out, v)
		}
	}
	return out
}

func artifactTexts(update *a2a.TaskArtifactUpdateEvent) []string {
	var texts []string
	for _, part := range update.Artifact.Parts {
		texts = append(texts, part.Text())
	}
	return texts
}

// withMeta returns a copy of base with extra added.
func withMeta(base, extra map[string]any) map[string]any {
	result := maps.Clone(base)
	maps.Copy(result, extra)
	return result
}

// failingSessions fails every session creation with "session creation failed", or with err when it is set.
type failingSessions struct {
	session.Service
	err error
}

func (s failingSessions) Create(context.Context, *session.CreateRequest) (*session.CreateResponse, error) {
	if s.err != nil {
		return nil, s.err
	}
	return nil, errors.New("session creation failed")
}

// providerWith returns a runner provider for run whose RunnerConfig uses sessions.
func providerWith(run *scriptedRun, sessions session.Service) RunnerProvider {
	cfg := RunnerConfig{AppName: hookAppName, Agent: utils.Must(agent.New(agent.Config{Name: "test"})), SessionService: sessions}
	return func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
		return cfg, &testRunner{runFunc: run.run}, nil
	}
}

// Fails if: the final events take the ids of the first event; the final artifact has no metadata; ids are
// written on a run without events; an event without converted parts does not count as the last event.
func TestExecute_LegacyFinalEventsCarryTheLastEventIDs(t *testing.T) {
	lastIDs := func(id, invocationID, author string) map[string]any {
		return withMeta(wantLegacyMeta(), map[string]any{"adk_invocation_id": invocationID, "adk_author": author, "adk_event_id": id})
	}
	paused := longRunningCall("c1", "ask")
	paused.ID, paused.InvocationID, paused.Author = "ev-2", "inv-2", "agent-b"
	testCases := []struct {
		name         string
		events       []*session.Event
		wantArtifact bool
		want         map[string]any
	}{
		{
			name:         "two events",
			events:       []*session.Event{textEventWithIDs("ev-1", "inv-1", "agent-a", "one"), textEventWithIDs("ev-2", "inv-2", "agent-b", "two")},
			wantArtifact: true,
			want:         lastIDs("ev-2", "inv-2", "agent-b"),
		},
		{
			name:   "paused by the last event",
			events: []*session.Event{textEventWithIDs("ev-1", "inv-1", "agent-a", "one"), paused},
			want:   lastIDs("ev-2", "inv-2", "agent-b"),
		},
		{name: "no events", want: wantLegacyMeta()},
		{
			name:         "last event without content",
			events:       []*session.Event{textEventWithIDs("ev-1", "inv-1", "agent-a", "one"), {ID: "ev-3", InvocationID: "inv-3", Author: "agent-c"}},
			wantArtifact: true,
			want:         lastIDs("ev-3", "inv-3", "agent-c"),
		},
		{
			name:         "empty ids",
			events:       []*session.Event{textEventWithIDs("ev-1", "", "", "x")},
			wantArtifact: true,
			want:         lastIDs("ev-1", "", ""),
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: newScriptedRun(tc.events...).provider()})

			res := collect(t.Context(), executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			artifacts := artifactUpdates(res.events)
			if tc.wantArtifact != (len(artifacts) == 1) {
				t.Fatalf("Execute() events = %v, want an artifact: %v", describe(res.events), tc.wantArtifact)
			}
			if tc.wantArtifact {
				if diff := cmp.Diff(tc.want, artifacts[0].Metadata); diff != "" {
					t.Errorf("final artifact metadata mismatch (-want +got):\n%s", diff)
				}
			}
			if diff := cmp.Diff(tc.want, lastStatus(t, res.events).Metadata); diff != "" {
				t.Errorf("final status metadata mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: the final artifact id is empty or the same for every execution.
func TestExecute_LegacyFinalArtifactGetsAFreshID(t *testing.T) {
	executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: newScriptedRun(textEvent("hi")).provider()})
	var ids []a2a.ArtifactID
	for range 2 {
		res := collect(t.Context(), executor, newHookRequest())
		artifacts := artifactUpdates(res.events)
		if len(res.errs) != 0 || len(artifacts) != 1 {
			t.Fatalf("Execute() = events %v, errors %v; want one artifact", describe(res.events), res.errs)
		}
		ids = append(ids, artifacts[0].Artifact.ID)
	}
	if ids[0] == "" || ids[0] == ids[1] {
		t.Errorf("artifact ids = %q, want two different non-empty ids", ids)
	}
}

// legacyPauseEvent is an event holding text and one long-running call named name.
func legacyPauseEvent(text, callID, name string) *session.Event {
	return &session.Event{
		Author:             "test",
		LongRunningToolIDs: []string{callID},
		LLMResponse: modelResponseFromParts(
			genai.NewPartFromText(text),
			&genai.Part{FunctionCall: &genai.FunctionCall{ID: callID, Name: name}},
		),
	}
}

// legacyErrorEvent is an error event with code and message and no content.
func legacyErrorEvent(code, msg string) *session.Event {
	ev := &session.Event{Author: "test"}
	ev.ErrorCode, ev.ErrorMessage = code, msg
	return ev
}

// Fails if: auth-required ranks below input-required; a later failed update does not replace the first; an update
// of equal priority does not replace the message; a credential request ends auth-required behind a2a-go v2.
func TestExecute_LegacyAggregationKeepsTheHigherPriorityMessage(t *testing.T) {
	testCases := []struct {
		name      string
		events    []*session.Event
		wantState a2a.TaskState
		wantTexts []string
	}{
		{
			name:      "auth then input",
			events:    []*session.Event{legacyPauseEvent("A1", "c1", "adk_request_credential"), legacyPauseEvent("I1", "c2", "ask")},
			wantState: a2a.TaskStateInputRequired,
			wantTexts: []string{"A1"},
		},
		{
			name:      "input then input",
			events:    []*session.Event{legacyPauseEvent("I1", "c1", "ask"), legacyPauseEvent("I2", "c2", "ask")},
			wantState: a2a.TaskStateInputRequired,
			wantTexts: []string{"I2"},
		},
		{
			name:      "auth then auth",
			events:    []*session.Event{legacyPauseEvent("A1", "c1", "adk_request_credential"), legacyPauseEvent("A2", "c2", "adk_request_credential")},
			wantState: a2a.TaskStateInputRequired,
			wantTexts: []string{"A2"},
		},
		{
			name:      "failed then failed",
			events:    []*session.Event{legacyErrorEvent("E1", "F1"), legacyErrorEvent("E2", "F2")},
			wantState: a2a.TaskStateFailed,
			wantTexts: []string{"F2"},
		},
		{
			name:      "failed then input",
			events:    []*session.Event{legacyErrorEvent("E1", "F1"), legacyPauseEvent("I1", "c1", "ask")},
			wantState: a2a.TaskStateFailed,
			wantTexts: []string{"F1"},
		},
		{
			name:      "failed then auth",
			events:    []*session.Event{legacyErrorEvent("E1", "F1"), legacyPauseEvent("A1", "c1", "adk_request_credential")},
			wantState: a2a.TaskStateFailed,
			wantTexts: []string{"F1"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: newScriptedRun(tc.events...).provider()})

			res := collect(t.Context(), executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			final := lastStatus(t, res.events)
			if final.Status.State != tc.wantState {
				t.Errorf("final state = %v, want %v (events %v)", final.Status.State, tc.wantState, describe(res.events))
			}
			if diff := cmp.Diff(tc.wantTexts, textsOf(final.Status.Message)); diff != "" {
				t.Errorf("final message texts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: the task result reads the converted events before the AfterEvent hooks; the state is rewritten to
// working before the hooks see it.
func TestExecute_LegacyAggregatorSeesOnlyWhatTheHooksReturn(t *testing.T) {
	t.Run("dropped pause", func(t *testing.T) {
		dropCalls := ExecuteInterceptor{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
			if update, ok := event.(*a2a.TaskStatusUpdateEvent); ok && update.Status.Message != nil {
				for _, part := range update.Status.Message.Parts {
					if _, ok := functionCallData(part); ok {
						return nil, nil
					}
				}
			}
			return []a2a.Event{event}, nil
		}}
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails:  true,
			RunnerProvider:      newScriptedRun(textEvent("before"), longRunningCall("c1", "ask")).provider(),
			ExecuteInterceptors: []ExecuteInterceptor{dropCalls},
		})

		res := collect(t.Context(), executor, newHookRequest())

		if diff := cmp.Diff(legacyTextStream, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"before"}, artifactTexts(artifactUpdates(res.events)[0])); diff != "" {
			t.Errorf("artifact texts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("replaced update", func(t *testing.T) {
		swap := ExecuteInterceptor{AfterEvent: func(ctx InterceptorContext, _ a2a.Event, _ *session.Event) ([]a2a.Event, error) {
			msg := a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("swapped"))
			return []a2a.Event{a2a.NewStatusUpdateEvent(ctx.RequestContext(), a2a.TaskStateFailed, msg)}, nil
		}}
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails:  true,
			RunnerProvider:      newScriptedRun(textEvent("x")).provider(),
			ExecuteInterceptors: []ExecuteInterceptor{swap},
		})

		res := collect(t.Context(), executor, newHookRequest())

		final := lastStatus(t, res.events)
		if final.Status.State != a2a.TaskStateFailed {
			t.Errorf("final state = %v, want failed (events %v)", final.Status.State, describe(res.events))
		}
		if diff := cmp.Diff([]string{"swapped"}, textsOf(final.Status.Message)); diff != "" {
			t.Errorf("final message texts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("hook sees the converted state", func(t *testing.T) {
		var seen []a2a.TaskState
		record := ExecuteInterceptor{AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
			if update, ok := event.(*a2a.TaskStatusUpdateEvent); ok {
				seen = append(seen, update.Status.State)
			}
			return []a2a.Event{event}, nil
		}}
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails:  true,
			RunnerProvider:      newScriptedRun(textEvent("t"), longRunningCall("c1", "ask")).provider(),
			ExecuteInterceptors: []ExecuteInterceptor{record},
		})

		res := collect(t.Context(), executor, newHookRequest())

		if diff := cmp.Diff([]a2a.TaskState{a2a.TaskStateWorking, a2a.TaskStateInputRequired}, seen); diff != "" {
			t.Errorf("states seen by the hook mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working", "status:working", "status:input_required"}, describe(res.events)); diff != "" {
			t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
		}
	})
}

// Fails if: an artifact update a converter returns sets the task result, so a second artifact is published.
func TestExecute_LegacyAggregatorLeavesArtifactUpdatesAlone(t *testing.T) {
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     newScriptedRun(textEvent("t")).provider(),
		LegacyEventConverter: func(ctx InterceptorContext, _ *session.Event, _ GenAIPartConverter) ([]a2a.Event, error) {
			update := a2a.NewArtifactEvent(ctx.RequestContext(), a2a.NewTextPart("x"))
			update.Artifact.ID = "art-1"
			return []a2a.Event{update}, nil
		},
	})

	res := collect(t.Context(), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "status:completed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	artifact := res.events[2].(*a2a.TaskArtifactUpdateEvent)
	if artifact.Artifact.ID != "art-1" || artifact.Append || artifact.LastChunk || artifact.Metadata != nil {
		t.Errorf("artifact update = id %q append %v last %v metadata %v, want art-1 false false nil", artifact.Artifact.ID, artifact.Append, artifact.LastChunk, artifact.Metadata)
	}
	if diff := cmp.Diff([]string{"x"}, artifactTexts(artifact)); diff != "" {
		t.Errorf("artifact texts mismatch (-want +got):\n%s", diff)
	}
	if msg := lastStatus(t, res.events).Status.Message; msg != nil {
		t.Errorf("final message = %v, want nil", msg)
	}
}

// Fails if: only a working update replaces the message while the result is working; the published update keeps
// its state; an artifact is made for a message without parts.
func TestExecute_LegacyAggregatorTreatsEveryOtherStateAsWorking(t *testing.T) {
	completedWith := func(msg *a2a.Message) LegacyEventConverter {
		return func(ctx InterceptorContext, _ *session.Event, _ GenAIPartConverter) ([]a2a.Event, error) {
			return []a2a.Event{a2a.NewStatusUpdateEvent(ctx.RequestContext(), a2a.TaskStateCompleted, msg)}, nil
		}
	}

	t.Run("message with parts", func(t *testing.T) {
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails:   true,
			RunnerProvider:       newScriptedRun(textEvent("t")).provider(),
			LegacyEventConverter: completedWith(a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("x"))),
		})

		res := collect(t.Context(), executor, newHookRequest())

		if diff := cmp.Diff(legacyTextStream, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"x"}, artifactTexts(res.events[3].(*a2a.TaskArtifactUpdateEvent))); diff != "" {
			t.Errorf("artifact texts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("message without parts", func(t *testing.T) {
		empty := a2a.NewMessage(a2a.MessageRoleAgent)
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails:   true,
			RunnerProvider:       newScriptedRun(textEvent("t")).provider(),
			LegacyEventConverter: completedWith(empty),
		})

		res := collect(t.Context(), executor, newHookRequest())

		if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working", "status:completed"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		if msg := lastStatus(t, res.events).Status.Message; msg == nil || msg.ID != empty.ID {
			t.Errorf("final message = %v, want the converter's empty message %q", msg, empty.ID)
		}
	})
}

// Fails if: the AfterAgent hooks run before the final artifact is yielded.
func TestExecute_LegacyFinalArtifactIsPublishedBeforeAfterAgentRuns(t *testing.T) {
	testCases := []struct {
		name     string
		hookErr  error
		want     []string
		wantText string
	}{
		{name: "hook passes the update", want: legacyTextStream},
		{
			name:     "hook fails",
			hookErr:  errors.New("after agent boom"),
			want:     []string{"task:submitted", "status:working", "status:working", "artifact", "status:failed"},
			wantText: "after agent boom",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var received []a2a.Event
			seenAtHook := -1
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     newScriptedRun(textEvent("hi")).provider(),
				ExecuteInterceptors: []ExecuteInterceptor{{
					AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
						seenAtHook = len(received)
						return final, tc.hookErr
					},
				}},
			})

			for event, err := range executor.Execute(t.Context(), newHookRequest()) {
				if err != nil {
					t.Fatalf("Execute() error = %v", err)
				}
				received = append(received, event)
			}

			if seenAtHook != 4 {
				t.Errorf("events received when AfterAgent ran = %d, want 4", seenAtHook)
			}
			if diff := cmp.Diff(tc.want, describe(received)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if tc.wantText != "" {
				if diff := cmp.Diff([]string{tc.wantText}, textsOf(lastStatus(t, received).Status.Message)); diff != "" {
					t.Errorf("failure texts mismatch (-want +got):\n%s", diff)
				}
			}
		})
	}
}

// Fails if: the final artifact passes the AfterEvent hooks or AfterEventCallback.
func TestExecute_LegacyFinalArtifactSkipsEventHooks(t *testing.T) {
	var seen []string
	callbackCalls := 0
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     newScriptedRun(textEvent("hi")).provider(),
		AfterEventCallback: func(ExecutorContext, *session.Event, *a2a.TaskArtifactUpdateEvent) error {
			callbackCalls++
			return nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{{
			AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				seen = append(seen, describe([]a2a.Event{event})[0])
				return []a2a.Event{event}, nil
			},
		}},
	})

	res := collect(t.Context(), executor, newHookRequest())

	if diff := cmp.Diff(legacyTextStream, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"status:working"}, seen); diff != "" {
		t.Errorf("events seen by the AfterEvent hook mismatch (-want +got):\n%s", diff)
	}
	if callbackCalls != 0 {
		t.Errorf("AfterEventCallback calls = %d, want 0", callbackCalls)
	}
}

// Fails if: the AfterAgent hooks run on a failure; the failure update or its message carries metadata or task ids.
func TestExecute_LegacyFailureSkipsAfterAgentHooks(t *testing.T) {
	testCases := []struct {
		name     string
		events   []*session.Event
		failWith error
		cfg      ExecutorConfig
		want     string
	}{
		{name: "runner error", failWith: errors.New("OOF"), want: "agent run failed: OOF"},
		{
			name:   "converter error",
			events: []*session.Event{textEvent("t")},
			cfg: ExecutorConfig{ExposeErrorDetails: true, LegacyEventConverter: func(InterceptorContext, *session.Event, GenAIPartConverter) ([]a2a.Event, error) {
				return nil, errors.New("conv boom")
			}},
			want: "conv boom",
		},
		{
			name:   "after event hook error",
			events: []*session.Event{textEvent("t")},
			cfg: ExecutorConfig{ExposeErrorDetails: true, ExecuteInterceptors: []ExecuteInterceptor{{
				AfterEvent: func(InterceptorContext, a2a.Event, *session.Event) ([]a2a.Event, error) {
					return nil, errors.New("hook boom")
				},
			}}},
			want: "hook boom",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			afterAgentCalls := 0
			run := newScriptedRun(tc.events...)
			run.failWith = tc.failWith
			cfg := tc.cfg
			cfg.ExposeErrorDetails = true
			cfg.RunnerProvider = run.provider()
			cfg.ExecuteInterceptors = append(cfg.ExecuteInterceptors, ExecuteInterceptor{
				AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
					afterAgentCalls++
					return final, nil
				},
			})
			executor := NewExecutor(cfg)

			res := collect(t.Context(), executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			final := lastStatus(t, res.events)
			if final.Status.State != a2a.TaskStateFailed {
				t.Fatalf("final state = %v, want failed (events %v)", final.Status.State, describe(res.events))
			}
			if diff := cmp.Diff([]string{tc.want}, textsOf(final.Status.Message)); diff != "" {
				t.Errorf("failure texts mismatch (-want +got):\n%s", diff)
			}
			if final.Metadata != nil || final.Status.Message.TaskID != "" || final.Status.Message.ContextID != "" {
				t.Errorf("failure update metadata %v, message task %q context %q; want nil, empty, empty", final.Metadata, final.Status.Message.TaskID, final.Status.Message.ContextID)
			}
			if n := len(artifactUpdates(res.events)); n != 0 {
				t.Errorf("artifact updates = %d, want 0", n)
			}
			if afterAgentCalls != 0 {
				t.Errorf("AfterAgent calls = %d, want 0", afterAgentCalls)
			}
		})
	}
}

// Fails if: a failure before the session is resolved passes AfterExecuteCallback; a later failure does not; a
// BeforeExecuteCallback that returns no context and no error lets the run go on.
func TestExecute_LegacyAfterExecuteCallbackSeesFailuresFromTheSessionOn(t *testing.T) {
	errOOF := errors.New("OOF")
	type callbackCall struct {
		state a2a.TaskState
		err   error
	}
	testCases := []struct {
		name       string
		cfg        func(run *scriptedRun) ExecutorConfig
		failWith   error
		rewrite    bool
		wantEvents []string
		wantCalls  int
		wantErr    func(error) bool
		wantText   string
	}{
		{
			name: "runner provider error",
			cfg: func(*scriptedRun) ExecutorConfig {
				return ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
					return RunnerConfig{}, nil, errors.New("provider boom")
				}}
			},
			wantText: "provider boom",
		},
		{
			name: "before execute callback error",
			cfg: func(run *scriptedRun) ExecutorConfig {
				return ExecutorConfig{
					ExposeErrorDetails: true,
					RunnerProvider:     run.provider(),
					BeforeExecuteCallback: func(context.Context, *a2asrv.ExecutorContext) (context.Context, error) {
						return nil, errors.New("no")
					},
				}
			},
			wantText: "before execute: no",
		},
		{
			name: "before execute callback returns no context",
			cfg: func(run *scriptedRun) ExecutorConfig {
				return ExecutorConfig{
					ExposeErrorDetails: true,
					RunnerProvider:     run.provider(),
					BeforeExecuteCallback: func(context.Context, *a2asrv.ExecutorContext) (context.Context, error) {
						return nil, nil
					},
				}
			},
			wantText: "before execute: callback returned nil context",
		},
		{
			name: "session creation failure",
			cfg: func(run *scriptedRun) ExecutorConfig {
				return ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: providerWith(run, failingSessions{Service: session.InMemoryService()})}
			},
			wantCalls: 1,
			wantErr: func(err error) bool {
				return err != nil && err.Error() == "failed to create a session: session creation failed"
			},
			wantText: "failed to create a session: session creation failed",
		},
		{
			name: "runner error",
			cfg: func(run *scriptedRun) ExecutorConfig {
				return ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()}
			},
			failWith:   errOOF,
			rewrite:    true,
			wantEvents: []string{"task:submitted", "status:working", "status:failed"},
			wantCalls:  1,
			wantErr:    func(err error) bool { return errors.Is(err, errOOF) },
			wantText:   "bar",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var calls []callbackCall
			run := newScriptedRun()
			run.failWith = tc.failWith
			cfg := tc.cfg(run)
			cfg.AfterExecuteCallback = func(_ ExecutorContext, final *a2a.TaskStatusUpdateEvent, err error) error {
				calls = append(calls, callbackCall{state: final.Status.State, err: err})
				if tc.rewrite {
					final.Status.Message = a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("bar"))
				}
				return nil
			}
			executor := NewExecutor(cfg)

			res := collect(t.Context(), executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			wantEvents := tc.wantEvents
			if wantEvents == nil {
				wantEvents = []string{"task:submitted", "status:failed"}
			}
			if diff := cmp.Diff(wantEvents, describe(res.events)); diff != "" {
				t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff([]string{tc.wantText}, textsOf(lastStatus(t, res.events).Status.Message)); diff != "" {
				t.Errorf("failure texts mismatch (-want +got):\n%s", diff)
			}
			if len(calls) != tc.wantCalls {
				t.Fatalf("AfterExecuteCallback calls = %d, want %d", len(calls), tc.wantCalls)
			}
			if tc.wantCalls == 1 {
				if calls[0].state != a2a.TaskStateFailed || !tc.wantErr(calls[0].err) {
					t.Errorf("AfterExecuteCallback saw state %v and error %v, want failed and the failure", calls[0].state, calls[0].err)
				}
			}
		})
	}
}

// Fails if: a cancellation at a legacy-stream step is published as a failed update or passes
// AfterExecuteCallback.
func TestExecute_LegacyCancellationIsReturnedNotPublished(t *testing.T) {
	canceled := fmt.Errorf("stopped: %w", context.Canceled)
	testCases := []struct {
		name string
		// cfg builds the config; cancel cancels the execution's context.
		cfg  func(run *scriptedRun, cancel context.CancelFunc) ExecutorConfig
		run  func() *scriptedRun
		want []string
	}{
		{
			name: "runner provider",
			cfg: func(*scriptedRun, context.CancelFunc) ExecutorConfig {
				return ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
					return RunnerConfig{}, nil, canceled
				}}
			},
			want: []string{"task:submitted"},
		},
		{
			name: "session service",
			cfg: func(run *scriptedRun, _ context.CancelFunc) ExecutorConfig {
				return ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: providerWith(run, failingSessions{Service: session.InMemoryService(), err: canceled})}
			},
			want: []string{"task:submitted"},
		},
		{
			name: "runner",
			cfg: func(run *scriptedRun, _ context.CancelFunc) ExecutorConfig {
				return ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()}
			},
			run: func() *scriptedRun {
				run := newScriptedRun(textEvent("t"))
				run.failWith = canceled
				return run
			},
			want: []string{"task:submitted", "status:working", "status:working"},
		},
		{
			name: "legacy converter",
			cfg: func(run *scriptedRun, _ context.CancelFunc) ExecutorConfig {
				return ExecutorConfig{
					ExposeErrorDetails: true,
					RunnerProvider:     run.provider(),
					LegacyEventConverter: func(InterceptorContext, *session.Event, GenAIPartConverter) ([]a2a.Event, error) {
						return nil, canceled
					},
				}
			},
			want: []string{"task:submitted", "status:working"},
		},
		{
			name: "after agent hook",
			cfg: func(run *scriptedRun, cancel context.CancelFunc) ExecutorConfig {
				return ExecutorConfig{
					ExposeErrorDetails: true,
					RunnerProvider:     run.provider(),
					ExecuteInterceptors: []ExecuteInterceptor{{
						AfterAgent: func(ctx InterceptorContext, _ *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
							cancel()
							return nil, ctx.Err()
						},
					}},
				}
			},
			want: []string{"task:submitted", "status:working", "status:working", "artifact"},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(textEvent("t"))
			if tc.run != nil {
				run = tc.run()
			}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			afterExecuteCalls := 0
			cfg := tc.cfg(run, cancel)
			cfg.AfterExecuteCallback = func(ExecutorContext, *a2a.TaskStatusUpdateEvent, error) error {
				afterExecuteCalls++
				return nil
			}
			executor := NewExecutor(cfg)

			res := collect(ctx, executor, newHookRequest())

			if len(res.errs) != 1 || !errors.Is(res.errs[0], context.Canceled) {
				t.Fatalf("Execute() errors = %v, want one cancellation", res.errs)
			}
			if diff := cmp.Diff(tc.want, describe(res.events)); diff != "" {
				t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if afterExecuteCalls != 0 {
				t.Errorf("AfterExecuteCallback calls = %d, want 0", afterExecuteCalls)
			}
		})
	}
}

// Fails if: the result of yielding the final artifact is ignored.
func TestExecute_LegacyConsumerStopAtTheFinalArtifactEndsQuietly(t *testing.T) {
	afterAgentCalls, afterExecuteCalls := 0, 0
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     newScriptedRun(textEvent("hi")).provider(),
		AfterExecuteCallback: func(ExecutorContext, *a2a.TaskStatusUpdateEvent, error) error {
			afterExecuteCalls++
			return nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{{
			AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				afterAgentCalls++
				return final, nil
			},
		}},
	})

	var received []a2a.Event
	for event, err := range executor.Execute(t.Context(), newHookRequest()) {
		if err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
		received = append(received, event)
		if _, ok := event.(*a2a.TaskArtifactUpdateEvent); ok {
			break
		}
	}

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working", "artifact"}, describe(received)); diff != "" {
		t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if afterAgentCalls != 0 || afterExecuteCalls != 0 {
		t.Errorf("AfterAgent calls %d and AfterExecuteCallback calls %d, want 0 and 0", afterAgentCalls, afterExecuteCalls)
	}
}

// Fails if: the legacy converter gets a filtered copy of the event, the request converter's session id, another
// context than the hooks, or a part converter other than the configured one.
func TestExecute_LegacyEventConverterReceivesTheExecutionContext(t *testing.T) {
	sentinel := func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) {
		return []*a2a.Part{a2a.NewTextPart("sentinel")}, nil
	}
	testCases := []struct {
		name          string
		partConverter GenAIPartConverter
		wantFirstPart string
	}{
		{name: "configured part converter", partConverter: sentinel, wantFirstPart: "sentinel"},
		{name: "no part converter"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			yielded := &session.Event{
				Author:             "test",
				LongRunningToolIDs: []string{"c1"},
				LLMResponse:        modelResponseFromParts(genai.NewPartFromText("t"), &genai.Part{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "ask"}}),
			}
			run := newScriptedRun(yielded)
			cfg := RunnerConfig{
				AppName:        "app-1",
				Agent:          utils.Must(agent.New(agent.Config{Name: "agent-1"})),
				SessionService: ixGeneratingSessions{Service: session.InMemoryService()},
			}
			type seenCall struct {
				appName, userID, sessionID string
				taskID                     a2a.TaskID
				sameEvent                  bool
				parts                      int
				longRunning                []string
				partConverterNil           bool
				firstPart                  string
			}
			var got seenCall
			var converterCtx, hookCtx InterceptorContext
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
					return cfg, &testRunner{runFunc: run.run}, nil
				},
				RequestConverter: func(context.Context, *a2asrv.ExecutorContext, A2APartConverter) (RunRequest, error) {
					return RunRequest{UserID: "u-1", Content: genai.NewContentFromText("hi", genai.RoleUser)}, nil
				},
				GenAIPartConverter: tc.partConverter,
				LegacyEventConverter: func(ctx InterceptorContext, event *session.Event, pc GenAIPartConverter) ([]a2a.Event, error) {
					converterCtx = ctx
					got = seenCall{
						appName: ctx.AppName(), userID: ctx.UserID(), sessionID: ctx.SessionID(), taskID: ctx.RequestContext().TaskID,
						sameEvent: event == yielded, parts: len(event.Content.Parts), longRunning: event.LongRunningToolIDs,
						partConverterNil: pc == nil,
					}
					if pc != nil {
						parts, err := pc(ctx, event, event.Content.Parts[0])
						if err != nil || len(parts) != 1 {
							return nil, fmt.Errorf("part converter = %v, %w", parts, err)
						}
						got.firstPart = parts[0].Text()
					}
					return LegacyEventToA2AEvents(ctx, event, pc)
				},
				ExecuteInterceptors: []ExecuteInterceptor{{
					AfterEvent: func(ctx InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
						hookCtx = ctx
						return []a2a.Event{event}, nil
					},
				}},
			})

			res := collect(t.Context(), executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			want := seenCall{
				appName: "app-1", userID: "u-1", sessionID: "generated-1", taskID: hookTaskID,
				sameEvent: true, parts: 2, longRunning: []string{"c1"},
				partConverterNil: tc.partConverter == nil, firstPart: tc.wantFirstPart,
			}
			if diff := cmp.Diff(want, got, cmp.AllowUnexported(seenCall{})); diff != "" {
				t.Errorf("LegacyEventConverter arguments mismatch (-want +got):\n%s", diff)
			}
			if converterCtx == nil || converterCtx != hookCtx {
				t.Errorf("LegacyEventConverter context %p, AfterEvent context %p, want the same non-nil value", converterCtx, hookCtx)
			}
		})
	}
}

// Fails if: the legacy converter's result is not checked as a whole before anything of it is published, or the
// converter is called again after a failure.
func TestExecute_LegacyEventConverterResultIsValidated(t *testing.T) {
	testCases := []struct {
		name     string
		result   func(InterceptorContext) ([]a2a.Event, error)
		want     []string
		wantText string
		calls    int
	}{
		{
			name: "nil element",
			result: func(ctx InterceptorContext) ([]a2a.Event, error) {
				return []a2a.Event{a2a.NewStatusUpdateEvent(ctx.RequestContext(), a2a.TaskStateWorking, a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("v"))), nil}, nil
			},
			want:     []string{"task:submitted", "status:working", "status:failed"},
			wantText: "event converter returned a nil event",
			calls:    1,
		},
		{
			name: "task",
			result: func(ctx InterceptorContext) ([]a2a.Event, error) {
				return []a2a.Event{a2a.NewSubmittedTask(ctx.RequestContext(), nil)}, nil
			},
			want:     []string{"task:submitted", "status:working", "status:failed"},
			wantText: "event converter returned an unsupported event",
			calls:    1,
		},
		{
			name: "message",
			result: func(InterceptorContext) ([]a2a.Event, error) {
				return []a2a.Event{a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("m"))}, nil
			},
			want:     []string{"task:submitted", "status:working", "status:failed"},
			wantText: "event converter returned an unsupported event",
			calls:    1,
		},
		{
			name:     "error",
			result:   func(InterceptorContext) ([]a2a.Event, error) { return nil, errors.New("conv boom") },
			want:     []string{"task:submitted", "status:working", "status:failed"},
			wantText: "conv boom",
			calls:    1,
		},
		{
			name:   "nil result",
			result: func(InterceptorContext) ([]a2a.Event, error) { return nil, nil },
			want:   []string{"task:submitted", "status:working", "status:completed"},
			calls:  2,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     newScriptedRun(textEvent("one"), textEvent("two")).provider(),
				LegacyEventConverter: func(ctx InterceptorContext, _ *session.Event, _ GenAIPartConverter) ([]a2a.Event, error) {
					calls++
					return tc.result(ctx)
				},
			})

			res := collect(t.Context(), executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff(tc.want, describe(res.events)); diff != "" {
				t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if tc.wantText != "" {
				if diff := cmp.Diff([]string{tc.wantText}, textsOf(lastStatus(t, res.events).Status.Message)); diff != "" {
					t.Errorf("failure texts mismatch (-want +got):\n%s", diff)
				}
			}
			if calls != tc.calls {
				t.Errorf("LegacyEventConverter calls = %d, want %d", calls, tc.calls)
			}
		})
	}
}

// Fails if: ADKEventConverterProvider is used on the legacy stream or LegacyEventConverter on the new one.
func TestExecute_EachStreamIgnoresTheOtherStreamsConverterSlot(t *testing.T) {
	t.Run("legacy stream", func(t *testing.T) {
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider:     newScriptedRun(textEvent("hi")).provider(),
			ADKEventConverterProvider: func(context.Context, a2a.TaskInfo, GenAIPartConverter) (ADKEventConverter, error) {
				t.Error("ADKEventConverterProvider called on the legacy stream")
				return nil, errors.New("unexpected")
			},
		})

		res := collect(t.Context(), executor, newHookRequest())

		if diff := cmp.Diff(legacyTextStream, describe(res.events)); diff != "" {
			t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("new stream", func(t *testing.T) {
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider:     newScriptedRun(textEvent("hi")).provider(),
			LegacyEventConverter: func(InterceptorContext, *session.Event, GenAIPartConverter) ([]a2a.Event, error) {
				t.Error("LegacyEventConverter called on the new stream")
				return nil, errors.New("unexpected")
			},
		})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

		if diff := cmp.Diff(newTextStream, describe(res.events)); diff != "" {
			t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
		}
	})
}

// Fails if: AfterEventCallback does not run on an artifact update a legacy converter returns, or its error does
// not fail the task.
func TestExecute_LegacyAfterEventCallbackSeesConverterArtifactUpdates(t *testing.T) {
	yielded := textEvent("t")
	converter := func(ctx InterceptorContext, _ *session.Event, _ GenAIPartConverter) ([]a2a.Event, error) {
		return []a2a.Event{a2a.NewArtifactEvent(ctx.RequestContext(), a2a.NewTextPart("x"))}, nil
	}

	t.Run("callback enriches the update", func(t *testing.T) {
		var gotEvent *session.Event
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails:   true,
			RunnerProvider:       newScriptedRun(yielded).provider(),
			LegacyEventConverter: converter,
			AfterEventCallback: func(_ ExecutorContext, event *session.Event, update *a2a.TaskArtifactUpdateEvent) error {
				gotEvent = event
				update.Artifact.Parts = append(update.Artifact.Parts, a2a.NewTextPart(" (enriched)"))
				return nil
			},
		})

		res := collect(t.Context(), executor, newHookRequest())

		artifacts := artifactUpdates(res.events)
		if len(artifacts) != 1 {
			t.Fatalf("Execute() events = %v, want one artifact update", describe(res.events))
		}
		if diff := cmp.Diff([]string{"x", " (enriched)"}, artifactTexts(artifacts[0])); diff != "" {
			t.Errorf("artifact texts mismatch (-want +got):\n%s", diff)
		}
		if gotEvent != yielded {
			t.Errorf("AfterEventCallback event = %p, want the runner's event %p", gotEvent, yielded)
		}
	})

	t.Run("callback fails", func(t *testing.T) {
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails:   true,
			RunnerProvider:       newScriptedRun(yielded).provider(),
			LegacyEventConverter: converter,
			AfterEventCallback: func(ExecutorContext, *session.Event, *a2a.TaskArtifactUpdateEvent) error {
				return errors.New("fail!")
			},
		})

		res := collect(t.Context(), executor, newHookRequest())

		final := lastStatus(t, res.events)
		if final.Status.State != a2a.TaskStateFailed {
			t.Errorf("final state = %v, want failed", final.Status.State)
		}
		if diff := cmp.Diff([]string{"fail!"}, textsOf(final.Status.Message)); diff != "" {
			t.Errorf("failure texts mismatch (-want +got):\n%s", diff)
		}
	})
}

// Fails if: the task result, the last event or converter state is shared between executions.
func TestExecute_LegacyConcurrentRequestsKeepSeparateResults(t *testing.T) {
	const n = 8
	agentValue := utils.Must(agent.New(agent.Config{Name: "test"}))
	sessions := session.InMemoryService()
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider: func(_ context.Context, r *a2asrv.ExecutorContext, _ *plugin.Plugin) (RunnerConfig, Runner, error) {
			var i int
			if _, err := fmt.Sscanf(string(r.TaskID), "task-%d", &i); err != nil {
				return RunnerConfig{}, nil, err
			}
			var event *session.Event
			if i%2 == 0 {
				event = legacyErrorEvent("E", fmt.Sprintf("fail-%d", i))
			} else {
				event = textEvent(fmt.Sprintf("ok-%d", i))
			}
			event.ID = fmt.Sprintf("ev-%d", i)
			run := newScriptedRun(event)
			return RunnerConfig{AppName: hookAppName, Agent: agentValue, SessionService: sessions}, &testRunner{runFunc: run.run}, nil
		},
	})

	results := make([]executeResult, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Go(func() {
			info := a2a.TaskInfo{TaskID: a2a.TaskID(fmt.Sprintf("task-%d", i)), ContextID: fmt.Sprintf("ctx-%d", i)}
			req := &a2asrv.ExecutorContext{TaskID: info.TaskID, ContextID: info.ContextID, Message: a2a.NewMessageForTask(a2a.MessageRoleUser, info, a2a.NewTextPart("hi"))}
			results[i] = collect(t.Context(), executor, req)
		})
	}
	wg.Wait()

	for i, res := range results {
		if len(res.errs) != 0 {
			t.Errorf("execution %d errors = %v, want none", i, res.errs)
			continue
		}
		final := lastStatus(t, res.events)
		if got := final.Metadata["adk_event_id"]; got != fmt.Sprintf("ev-%d", i) {
			t.Errorf("execution %d final adk_event_id = %v, want ev-%d", i, got, i)
		}
		if i%2 == 0 {
			if final.Status.State != a2a.TaskStateFailed || !cmp.Equal(textsOf(final.Status.Message), []string{fmt.Sprintf("fail-%d", i)}) {
				t.Errorf("execution %d final = %v %v, want failed [fail-%d]", i, final.Status.State, textsOf(final.Status.Message), i)
			}
			continue
		}
		artifacts := artifactUpdates(res.events)
		if final.Status.State != a2a.TaskStateCompleted || len(artifacts) != 1 || !cmp.Equal(artifactTexts(artifacts[0]), []string{fmt.Sprintf("ok-%d", i)}) {
			t.Errorf("execution %d = %v, want completed after one artifact [ok-%d]", i, describe(res.events), i)
		}
	}
}

// pendingCallsTask is a stored input-required task whose status message holds the given function calls, of which
// only those in marked are marked adk_is_long_running.
func pendingCallsTask(t *testing.T, ids, marked []string) *a2a.Task {
	t.Helper()
	var calls []*genai.Part
	for _, id := range ids {
		calls = append(calls, &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: "ask"}})
	}
	parts, err := ToA2AParts(calls, marked)
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v", err)
	}
	return &a2a.Task{
		ID:        hookTaskID,
		ContextID: hookContextID,
		Status:    a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: a2a.NewMessageForTask(a2a.MessageRoleAgent, hookTask, parts...)},
	}
}

// Fails if: function calls that are not marked count as pending beside marked ones; a message that marks no call
// leaves no call pending.
func TestHandleInputRequired_PendingCallsAreTheLongRunningOnes(t *testing.T) {
	response := func(id string) *genai.Part {
		return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id, Name: "ask", Response: map[string]any{"ok": true}}}
	}
	testCases := []struct {
		name     string
		task     func(*testing.T) *a2a.Task
		content  *genai.Content
		wantCall string // empty when no reply is wanted
	}{
		{
			name:    "marked call answered",
			task:    func(t *testing.T) *a2a.Task { return pendingCallsTask(t, []string{"c1", "c2"}, []string{"c2"}) },
			content: &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{response("c2")}},
		},
		{
			name:     "nothing answered",
			task:     func(t *testing.T) *a2a.Task { return pendingCallsTask(t, []string{"c1", "c2"}, []string{"c2"}) },
			content:  genai.NewContentFromText("hi", genai.RoleUser),
			wantCall: "c2",
		},
		{
			name:     "unmarked call answered",
			task:     func(t *testing.T) *a2a.Task { return pendingCallsTask(t, []string{"c1", "c2"}, []string{"c2"}) },
			content:  &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{response("c1")}},
			wantCall: "c2",
		},
		{
			name:     "no call marked",
			task:     func(t *testing.T) *a2a.Task { return pendingCallsTask(t, []string{"c1"}, nil) },
			content:  genai.NewContentFromText("hi", genai.RoleUser),
			wantCall: "c1",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			req := newHookRequest()
			req.StoredTask = tc.task(t)

			got, err := HandleInputRequired(req, tc.content)
			if err != nil {
				t.Fatalf("HandleInputRequired() error = %v", err)
			}
			if tc.wantCall == "" {
				if got != nil {
					t.Errorf("HandleInputRequired() = %v, want nil", textsOf(got.Status.Message))
				}
				return
			}
			if got == nil {
				t.Fatalf("HandleInputRequired() = nil, want a reply naming %s", tc.wantCall)
			}
			parts := got.Status.Message.Parts
			wantText := fmt.Sprintf("no input provided for function call ID %q", tc.wantCall)
			if got.Status.State != a2a.TaskStateInputRequired || parts[len(parts)-1].Text() != wantText {
				t.Errorf("HandleInputRequired() = state %v, last part %q; want input-required, %q", got.Status.State, parts[len(parts)-1].Text(), wantText)
			}
		})
	}
}

// Fails if: Cleanup cancels the remote task of a call that is not pending, or cancels one task once per pending
// call.
func TestExecutor_Cleanup_CancelsOnlyTheRemoteTasksOfPendingCalls(t *testing.T) {
	const (
		appName   = "app"
		agentName = "remote"
		contextID = "ctx-1"
	)
	testCases := []struct {
		name        string
		taskOfCall  map[string]string // remote task id of the session event of each call; one event per task id
		wantCancels []string
	}{
		{name: "both calls from one remote task", taskOfCall: map[string]string{"c1": "rt-1", "c2": "rt-1"}, wantCancels: []string{"rt-1"}},
		{name: "calls from two remote tasks", taskOfCall: map[string]string{"c1": "rt-1", "c2": "rt-2"}, wantCancels: []string{"rt-2"}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var mu sync.Mutex
			var canceled []string
			inner := a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(cancelOnlyExecutor{}))
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if id, ok := peekCancelTaskID(r); ok {
					mu.Lock()
					canceled = append(canceled, id)
					mu.Unlock()
				}
				inner.ServeHTTP(w, r)
			}))
			defer srv.Close()
			card := &a2a.AgentCard{
				Name:                agentName,
				SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC)},
			}
			factory := a2aclient.NewFactory()
			remoteCfg := &iremoteagent.A2AServerConfig{
				AgentCard: card,
				ClientProvider: clientProviderFunc(func(ctx context.Context, c *a2a.AgentCard) (iremoteagent.A2AClient, error) {
					return factory.CreateFromCard(ctx, c)
				}),
			}

			ctx := t.Context()
			svc := session.InMemoryService()
			created, err := svc.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "A2A_USER_" + contextID, SessionID: contextID})
			if err != nil {
				t.Fatalf("sessionService.Create() error = %v", err)
			}
			callsOfTask := map[string][]*genai.Part{}
			var taskOrder []string
			for _, id := range []string{"c1", "c2"} {
				taskID := tc.taskOfCall[id]
				if _, ok := callsOfTask[taskID]; !ok {
					taskOrder = append(taskOrder, taskID)
				}
				callsOfTask[taskID] = append(callsOfTask[taskID], &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: "ask"}})
			}
			for _, taskID := range taskOrder {
				event := session.NewEvent(ctx, "invocation")
				event.Author = agentName
				event.Content = &genai.Content{Role: string(genai.RoleModel), Parts: callsOfTask[taskID]}
				event.CustomMetadata = map[string]any{customMetaTaskIDKey: taskID, customMetaContextIDKey: contextID}
				if err := svc.AppendEvent(ctx, created.Session, event); err != nil {
					t.Fatalf("sessionService.AppendEvent() error = %v", err)
				}
			}

			cfg := RunnerConfig{AppName: appName, Agent: newRemoteStateAgent(t, agentName, remoteCfg), SessionService: svc}
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
					return cfg, nil, nil
				},
			})
			stored := pendingCallsTask(t, []string{"c1", "c2"}, []string{"c2"})
			stored.ContextID = contextID
			result := &a2a.Task{ID: stored.ID, ContextID: contextID, Status: a2a.TaskStatus{State: a2a.TaskStateCanceled}}
			reqCtx := &a2asrv.ExecutorContext{TaskID: stored.ID, ContextID: contextID, StoredTask: stored}

			executor.Cleanup(ctx, reqCtx, result, nil)

			mu.Lock()
			defer mu.Unlock()
			if diff := cmp.Diff(tc.wantCancels, canceled, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("CancelTask requests to the sub-agent mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: a failure after BeforeExecuteCallback carries the ids the callback left instead of the announced
// task's, or a changed id is followed.
func TestExecute_LegacyRequestEditedByBeforeExecuteCallbackKeepsTheTaskIDs(t *testing.T) {
	testCases := []struct {
		name     string
		edit     func(*a2asrv.ExecutorContext)
		wantText string
	}{
		{name: "task ID removed", edit: func(r *a2asrv.ExecutorContext) { r.TaskID = "" }, wantText: "task ID not provided"},
		{name: "task ID changed", edit: func(r *a2asrv.ExecutorContext) { r.TaskID = "task-2" }, wantText: "task ID changed by before execute callback"},
		{name: "context ID changed", edit: func(r *a2asrv.ExecutorContext) { r.ContextID = "ctx-2" }, wantText: "context ID changed by before execute callback"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     newScriptedRun(textEvent("t")).provider(),
				BeforeExecuteCallback: func(ctx context.Context, r *a2asrv.ExecutorContext) (context.Context, error) {
					tc.edit(r)
					return ctx, nil
				},
			})

			res := collect(t.Context(), executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff([]string{"task:submitted", "status:failed"}, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if task := res.events[0].(*a2a.Task); task.ID != hookTaskID {
				t.Errorf("Task ID = %q, want %q", task.ID, hookTaskID)
			}
			failed := lastStatus(t, res.events)
			if failed.TaskID != hookTaskID || failed.ContextID != hookContextID {
				t.Errorf("failed update ids = %q %q, want %q %q", failed.TaskID, failed.ContextID, hookTaskID, hookContextID)
			}
			if diff := cmp.Diff([]string{tc.wantText}, textsOf(failed.Status.Message)); diff != "" {
				t.Errorf("failure texts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: the legacy stream drops the continuation check; the reply carries ADKExtensionURI or loses the
// invocation keys; the reply passes an AfterEvent or AfterAgent hook or AfterExecuteCallback.
func TestExecute_LegacyContinuationReplyIsYieldedAsBuilt(t *testing.T) {
	callParts, err := ToA2AParts([]*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "ask"}}}, []string{"c1"})
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v", err)
	}
	parts := append([]*a2a.Part{a2a.NewTextPart("need")}, callParts...)
	afterEventCalls, afterAgentCalls, afterExecuteCalls := 0, 0, 0
	run := newScriptedRun(textEvent("t"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		AfterExecuteCallback: func(ExecutorContext, *a2a.TaskStatusUpdateEvent, error) error {
			afterExecuteCalls++
			return nil
		},
		ExecuteInterceptors: []ExecuteInterceptor{{
			AfterEvent: func(_ InterceptorContext, event a2a.Event, _ *session.Event) ([]a2a.Event, error) {
				afterEventCalls++
				return []a2a.Event{event}, nil
			},
			AfterAgent: func(_ InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				afterAgentCalls++
				return final, nil
			},
		}},
	})
	req := newHookRequest()
	req.StoredTask = &a2a.Task{
		ID:        hookTaskID,
		ContextID: hookContextID,
		Status:    a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: a2a.NewMessageForTask(a2a.MessageRoleAgent, hookTask, parts...)},
	}

	res := collect(t.Context(), executor, req)

	if len(res.errs) != 0 {
		t.Fatalf("Execute() errors = %v, want none", res.errs)
	}
	if diff := cmp.Diff([]string{"status:input_required"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	reply := res.events[0].(*a2a.TaskStatusUpdateEvent)
	replyParts := reply.Status.Message.Parts
	if got := replyParts[len(replyParts)-1].Text(); got != `no input provided for function call ID "c1"` {
		t.Errorf("reply last part = %q, want the missing-input text for c1", got)
	}
	if diff := cmp.Diff(wantLegacyMeta(), reply.Metadata); diff != "" {
		t.Errorf("reply metadata mismatch (-want +got):\n%s", diff)
	}
	if n := len(run.runCalls()); n != 0 {
		t.Errorf("runner called %d times, want 0", n)
	}
	if afterEventCalls != 0 || afterAgentCalls != 0 || afterExecuteCalls != 0 {
		t.Errorf("AfterEvent %d, AfterAgent %d, AfterExecuteCallback %d calls; want 0, 0, 0", afterEventCalls, afterAgentCalls, afterExecuteCalls)
	}
}

// Fails if: a stored status message that cannot be parsed is ignored, so the agent runs, or the parse error is
// published instead of returned.
func TestExecute_LegacyUnparsableStoredStatusMessageIsReturned(t *testing.T) {
	run := newScriptedRun(textEvent("t"))
	executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: run.provider()})
	req := newHookRequest()
	req.StoredTask = &a2a.Task{
		ID:        hookTaskID,
		ContextID: hookContextID,
		Status:    a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: a2a.NewMessageForTask(a2a.MessageRoleAgent, hookTask, (*a2a.Part)(nil))},
	}

	res := collect(t.Context(), executor, req)

	var errTexts []string
	for _, err := range res.errs {
		errTexts = append(errTexts, err.Error())
	}
	if diff := cmp.Diff([]string{"failed to parse task status message: part 0: nil part"}, errTexts); diff != "" {
		t.Errorf("Execute() errors mismatch (-want +got):\n%s", diff)
	}
	if len(res.events) != 0 {
		t.Errorf("Execute() events = %v, want none", describe(res.events))
	}
	if n := len(run.runCalls()); n != 0 {
		t.Errorf("runner called %d times, want 0", n)
	}
}

// Fails if: the legacy stream fails the task on a compaction failure the runner reports after the answer, or on a
// nil event from the runner.
func TestExecute_LegacyRunSkipsCompactionFailuresAndNilEvents(t *testing.T) {
	testCases := []struct {
		name string
		run  func() *scriptedRun
	}{
		{
			name: "compaction failure after the answer",
			run: func() *scriptedRun {
				run := newScriptedRun(textEvent("t"))
				run.failWith = fmt.Errorf("store summary: %w", compaction.ErrCompaction)
				return run
			},
		},
		{
			name: "nil event before the answer",
			run:  func() *scriptedRun { return newScriptedRun(nil, textEvent("t")) },
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			executor := NewExecutor(ExecutorConfig{ExposeErrorDetails: true, RunnerProvider: tc.run().provider()})

			res := collect(t.Context(), executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff(legacyTextStream, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff([]string{"t"}, artifactTexts(artifactUpdates(res.events)[0])); diff != "" {
				t.Errorf("artifact texts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
