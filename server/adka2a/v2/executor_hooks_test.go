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
	"sync"
	"sync/atomic"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

var hookTask = a2a.TaskInfo{TaskID: hookTaskID, ContextID: hookContextID}

// converterProvider returns a provider whose converter answers each call with
// the next entry of results; calls past the end get no events.
func converterProvider(results ...func(*session.Event) ([]a2a.Event, error)) ADKEventConverterProvider {
	return func(context.Context, a2a.TaskInfo, GenAIPartConverter) (ADKEventConverter, error) {
		n := 0
		return func(_ context.Context, event *session.Event) ([]a2a.Event, error) {
			if n >= len(results) {
				return nil, nil
			}
			result := results[n]
			n++
			return result(event)
		}, nil
	}
}

func textEvent(text string) *session.Event {
	return &session.Event{Author: "test", LLMResponse: modelResponseFromParts(genai.NewPartFromText(text))}
}

func TestExecute_EventConverterOutputIsPublishedWithInvocationMetadata(t *testing.T) {
	t.Run("output merged in order", func(t *testing.T) {
		shared := map[string]any{"custom": "x", "adk_user_id": "spoofed"}
		run := newScriptedRun(textEvent("one"), textEvent("two"))
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider:     run.provider(),
			ADKEventConverterProvider: converterProvider(func(*session.Event) ([]a2a.Event, error) {
				artifact := a2a.NewArtifactEvent(hookTask, a2a.NewTextPart("a"))
				artifact.Metadata = shared
				return []a2a.Event{artifact, a2a.NewStatusUpdateEvent(hookTask, a2a.TaskStateWorking, nil)}, nil
			}),
		})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

		if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "status:working", "status:completed"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		wantArtifactMeta := map[string]any{"custom": "x", "adk_app_name": hookAppName, "adk_user_id": hookUserID, "adk_session_id": hookContextID, ADKExtensionURI: wantExtensionValue()}
		if diff := cmp.Diff(wantArtifactMeta, res.events[2].Meta()); diff != "" {
			t.Errorf("artifact metadata mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(wantInvocationMeta(), res.events[3].Meta()); diff != "" {
			t.Errorf("converter status metadata mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(map[string]any{"custom": "x", "adk_user_id": "spoofed"}, shared); diff != "" {
			t.Errorf("converter's shared map was written (-want +got):\n%s", diff)
		}
	})

	t.Run("extension value set by converter replaced", func(t *testing.T) {
		run := newScriptedRun(textEvent("one"))
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails: true,
			RunnerProvider:     run.provider(),
			ADKEventConverterProvider: converterProvider(func(*session.Event) ([]a2a.Event, error) {
				update := a2a.NewStatusUpdateEvent(hookTask, a2a.TaskStateWorking, nil)
				update.Metadata = map[string]any{ADKExtensionURI: true}
				return []a2a.Event{update}, nil
			}),
		})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

		if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:working", "status:completed"}, describe(res.events)); diff != "" {
			t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
		}
		want := map[string]any{"adk_agent_executor_v2": true}
		if diff := cmp.Diff(want, res.events[2].Meta()[ADKExtensionURI]); diff != "" {
			t.Errorf("converter status %s value mismatch (-want +got):\n%s", ADKExtensionURI, diff)
		}
	})

	t.Run("empty output publishes nothing", func(t *testing.T) {
		run := newScriptedRun(textEvent("one"))
		executor := NewExecutor(ExecutorConfig{
			ExposeErrorDetails:        true,
			RunnerProvider:            run.provider(),
			ADKEventConverterProvider: converterProvider(func(*session.Event) ([]a2a.Event, error) { return nil, nil }),
		})

		res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

		if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:completed"}, describe(res.events)); diff != "" {
			t.Errorf("Execute() events mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestExecute_EventConverterSeesFilteredCopy(t *testing.T) {
	runnerEvent := &session.Event{
		Author:             "test",
		LongRunningToolIDs: []string{"c1"},
		LLMResponse: modelResponseFromParts(
			genai.NewPartFromText("hello"),
			&genai.Part{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "ask"}},
		),
	}
	run := newScriptedRun(runnerEvent)
	var seen []*genai.Part
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		ADKEventConverterProvider: converterProvider(func(event *session.Event) ([]a2a.Event, error) {
			seen = event.Content.Parts
			return nil, nil
		}),
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if len(seen) != 1 || seen[0].Text != "hello" {
		t.Errorf("converter saw parts %+v, want one text part %q", seen, "hello")
	}
	if n := len(runnerEvent.Content.Parts); n != 2 {
		t.Errorf("runner's event has %d parts after the run, want 2", n)
	}
	final := lastStatus(t, res.events)
	if final.Status.State != a2a.TaskStateInputRequired {
		t.Fatalf("final state = %s, want input-required", final.Status.State)
	}
	if data, _ := final.Status.Message.Parts[0].Data().(map[string]any); data["id"] != "c1" {
		t.Errorf("final message part 0 data = %v, want the call c1", final.Status.Message.Parts[0].Data())
	}
}

func TestExecute_AfterEventCallbackRunsForConverterArtifactUpdates(t *testing.T) {
	run := newScriptedRun(textEvent("one"))
	var authors []string
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		ADKEventConverterProvider: converterProvider(func(*session.Event) ([]a2a.Event, error) {
			return []a2a.Event{
				a2a.NewArtifactEvent(hookTask, a2a.NewTextPart("a")),
				a2a.NewStatusUpdateEvent(hookTask, a2a.TaskStateWorking, nil),
			}, nil
		}),
		AfterEventCallback: func(_ ExecutorContext, event *session.Event, processed *a2a.TaskArtifactUpdateEvent) error {
			authors = append(authors, event.Author)
			processed.Artifact.Parts = a2a.ContentParts{a2a.NewTextPart("edited")}
			processed.Metadata["edited"] = true
			return nil
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if diff := cmp.Diff([]string{"test"}, authors); diff != "" {
		t.Errorf("AfterEventCallback authors mismatch (-want +got):\n%s", diff)
	}
	artifact, ok := res.events[2].(*a2a.TaskArtifactUpdateEvent)
	if !ok {
		t.Fatalf("event 2 = %T, want *a2a.TaskArtifactUpdateEvent", res.events[2])
	}
	if got := artifact.Artifact.Parts[0].Text(); got != "edited" {
		t.Errorf("published artifact text = %q, want %q", got, "edited")
	}
	// The callback's edit of one event's metadata stays on that event.
	if _, ok := lastStatus(t, res.events).Metadata["edited"]; ok {
		t.Errorf("final status metadata = %v, want no key edited", lastStatus(t, res.events).Metadata)
	}
}

func TestExecute_EventConverterErrorFailsTask(t *testing.T) {
	run := newScriptedRun(textEvent("one"), textEvent("two"), textEvent("three"))
	var afterErr error
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		ADKEventConverterProvider: converterProvider(
			func(*session.Event) ([]a2a.Event, error) {
				return []a2a.Event{a2a.NewArtifactEvent(hookTask, a2a.NewTextPart("a"))}, nil
			},
			func(*session.Event) ([]a2a.Event, error) { return nil, errors.New("converter boom") },
		),
		AfterExecuteCallback: func(_ ExecutorContext, _ *a2a.TaskStatusUpdateEvent, err error) error {
			afterErr = err
			return nil
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "status:failed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	failed := lastStatus(t, res.events)
	if diff := cmp.Diff([]string{"converter boom"}, statusTexts(failed)); diff != "" {
		t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
	}
	if _, ok := failed.Status.Message.Parts[0].Meta()[metadataIsErrMessageKey]; ok {
		t.Errorf("failed part has %s, want none", metadataIsErrMessageKey)
	}
	for k, v := range map[string]any{"adk_app_name": hookAppName, "adk_user_id": hookUserID, "adk_session_id": hookContextID} {
		if failed.Metadata[k] != v {
			t.Errorf("failed Metadata[%s] = %v, want %v", k, failed.Metadata[k], v)
		}
	}
	if n := run.yieldedCount(); n != 2 {
		t.Errorf("runner yielded %d events, want 2", n)
	}
	if afterErr == nil || afterErr.Error() != "converter boom" {
		t.Errorf("AfterExecuteCallback error = %v, want converter boom", afterErr)
	}
}

func TestExecute_ProviderFailureFailsTask(t *testing.T) {
	testCases := []struct {
		name     string
		conv     ADKEventConverter
		err      error
		wantText string
	}{
		{name: "error", err: errors.New("provider boom"), wantText: "provider boom"},
		{name: "nil converter", wantText: "event converter provider returned no converter"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(textEvent("one"))
			afterCalls := 0
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				ADKEventConverterProvider: func(context.Context, a2a.TaskInfo, GenAIPartConverter) (ADKEventConverter, error) {
					return tc.conv, tc.err
				},
				AfterExecuteCallback: func(ExecutorContext, *a2a.TaskStatusUpdateEvent, error) error {
					afterCalls++
					return nil
				},
			})

			res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

			if len(res.errs) != 0 {
				t.Fatalf("Execute() errors = %v, want none", res.errs)
			}
			if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:failed"}, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			failed := lastStatus(t, res.events)
			if diff := cmp.Diff([]string{tc.wantText}, statusTexts(failed)); diff != "" {
				t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
			}
			if _, ok := failed.Status.Message.Parts[0].Meta()[metadataIsErrMessageKey]; ok {
				t.Errorf("failed part has %s, want none", metadataIsErrMessageKey)
			}
			if n := len(run.runCalls()); n != 0 {
				t.Errorf("runner called %d times, want 0", n)
			}
			if afterCalls != 1 {
				t.Errorf("AfterExecuteCallback called %d times, want 1", afterCalls)
			}
		})
	}
}

func TestExecute_ProviderStateIsPerRunUnderConcurrency(t *testing.T) {
	const runs = 8
	run := newScriptedRun(textEvent("a"), textEvent("b"), textEvent("c"))
	shared := map[string]any{"shared": true}
	var providerCalls atomic.Int32
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		ADKEventConverterProvider: func(_ context.Context, task a2a.TaskInfo, _ GenAIPartConverter) (ADKEventConverter, error) {
			providerCalls.Add(1)
			n := 0
			return func(context.Context, *session.Event) ([]a2a.Event, error) {
				n++
				artifact := a2a.NewArtifactEvent(task, a2a.NewTextPart(fmt.Sprintf("%s-%d", task.ContextID, n)))
				artifact.Metadata = shared
				return []a2a.Event{artifact}, nil
			}, nil
		},
	})

	got := make([][]string, runs)
	var wg sync.WaitGroup
	for i := range runs {
		wg.Go(func() {
			req := newHookRequest()
			req.ContextID = fmt.Sprintf("ctx-%d", i)
			req.TaskID = a2a.TaskID(fmt.Sprintf("task-%d", i))
			for _, event := range collect(requestADKExtension(t.Context()), executor, req).events {
				if artifact, ok := event.(*a2a.TaskArtifactUpdateEvent); ok {
					got[i] = append(got[i], artifact.Artifact.Parts[0].Text())
				}
			}
		})
	}
	wg.Wait()

	for i := range runs {
		want := []string{fmt.Sprintf("ctx-%d-1", i), fmt.Sprintf("ctx-%d-2", i), fmt.Sprintf("ctx-%d-3", i)}
		if diff := cmp.Diff(want, got[i]); diff != "" {
			t.Errorf("run %d artifact texts mismatch (-want +got):\n%s", i, diff)
		}
	}
	if n := providerCalls.Load(); n != runs {
		t.Errorf("provider called %d times, want %d", n, runs)
	}
}

func TestExecute_EventConverterKeepsTerminalActions(t *testing.T) {
	run := newScriptedRun(&session.Event{
		Author:      "test",
		LLMResponse: model.LLMResponse{},
		Actions:     session.EventActions{Escalate: true, TransferToAgent: "other"},
	})
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails:        true,
		RunnerProvider:            run.provider(),
		ADKEventConverterProvider: converterProvider(),
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	final := lastStatus(t, res.events)
	if final.Status.State != a2a.TaskStateCompleted {
		t.Fatalf("final state = %s, want completed", final.Status.State)
	}
	if final.Metadata[metadataEscalateKey] != true || final.Metadata[metadataTransferToAgentKey] != "other" {
		t.Errorf("final metadata = %v, want %s true and %s other", final.Metadata, metadataEscalateKey, metadataTransferToAgentKey)
	}
}

func TestExecute_EventConverterRejectsInvalidResult(t *testing.T) {
	testCases := []struct {
		name     string
		invalid  a2a.Event
		wantText string
	}{
		{name: "nil interface", invalid: nil, wantText: "event converter returned a nil event"},
		{name: "nil pointer", invalid: (*a2a.TaskArtifactUpdateEvent)(nil), wantText: "event converter returned a nil event"},
		{name: "nil status update pointer", invalid: (*a2a.TaskStatusUpdateEvent)(nil), wantText: "event converter returned a nil event"},
		{name: "message", invalid: a2a.NewMessageForTask(a2a.MessageRoleAgent, hookTask, a2a.NewTextPart("m")), wantText: "event converter returned an unsupported event"},
		{name: "task", invalid: a2a.NewSubmittedTask(hookTask, nil), wantText: "event converter returned an unsupported event"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(textEvent("one"), textEvent("two"), textEvent("three"))
			afterEventCalls := 0
			executor := NewExecutor(ExecutorConfig{
				ExposeErrorDetails: true,
				RunnerProvider:     run.provider(),
				ADKEventConverterProvider: converterProvider(func(*session.Event) ([]a2a.Event, error) {
					return []a2a.Event{a2a.NewArtifactEvent(hookTask, a2a.NewTextPart("ok")), tc.invalid}, nil
				}),
				AfterEventCallback: func(ExecutorContext, *session.Event, *a2a.TaskArtifactUpdateEvent) error {
					afterEventCalls++
					return nil
				},
			})

			res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

			if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:failed"}, describe(res.events)); diff != "" {
				t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
			}
			failed := lastStatus(t, res.events)
			if diff := cmp.Diff([]string{tc.wantText}, statusTexts(failed)); diff != "" {
				t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
			}
			if _, ok := failed.Status.Message.Parts[0].Meta()[metadataIsErrMessageKey]; ok {
				t.Errorf("failed part has %s, want none", metadataIsErrMessageKey)
			}
			if failed.Metadata["adk_app_name"] != hookAppName || failed.Metadata["adk_session_id"] != hookContextID {
				t.Errorf("failed metadata = %v, want the invocation keys", failed.Metadata)
			}
			if n := run.yieldedCount(); n != 1 {
				t.Errorf("runner yielded %d events, want 1", n)
			}
			if afterEventCalls != 0 {
				t.Errorf("AfterEventCallback called %d times, want 0", afterEventCalls)
			}
		})
	}
}

// Fails if: an error event is not recorded when an event converter is set, so the run ends completed.
func TestExecute_ErrorEventFailsTaskWithEventConverter(t *testing.T) {
	run := newScriptedRun(&session.Event{
		Author:      "test",
		LLMResponse: model.LLMResponse{ErrorCode: "E", ErrorMessage: "boom"},
	})
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails:        true,
		RunnerProvider:            run.provider(),
		ADKEventConverterProvider: converterProvider(func(*session.Event) ([]a2a.Event, error) { return nil, nil }),
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "status:failed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"boom"}, statusTexts(lastStatus(t, res.events))); diff != "" {
		t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: the provider does not receive ExecutorConfig.GenAIPartConverter.
func TestExecute_EventConverterProviderReceivesPartConverter(t *testing.T) {
	run := newScriptedRun(textEvent("one"))
	executor := NewExecutor(ExecutorConfig{
		ExposeErrorDetails: true,
		RunnerProvider:     run.provider(),
		GenAIPartConverter: func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			return []*a2a.Part{a2a.NewTextPart("custom:" + part.Text)}, nil
		},
		ADKEventConverterProvider: func(_ context.Context, task a2a.TaskInfo, partConverter GenAIPartConverter) (ADKEventConverter, error) {
			if partConverter == nil {
				return nil, errors.New("no part converter")
			}
			return func(ctx context.Context, event *session.Event) ([]a2a.Event, error) {
				parts, err := partConverter(ctx, event, event.Content.Parts[0])
				if err != nil {
					return nil, err
				}
				return []a2a.Event{a2a.NewArtifactEvent(task, parts...)}, nil
			}, nil
		},
	})

	res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

	if diff := cmp.Diff([]string{"task:submitted", "status:working", "artifact", "status:completed"}, describe(res.events)); diff != "" {
		t.Fatalf("Execute() events mismatch (-want +got):\n%s", diff)
	}
	if got := res.events[2].(*a2a.TaskArtifactUpdateEvent).Artifact.Parts[0].Text(); got != "custom:one" {
		t.Errorf("artifact text = %q, want %q", got, "custom:one")
	}
}
