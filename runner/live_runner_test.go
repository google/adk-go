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

package runner

import (
	"context"
	"errors"
	"iter"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"go.opentelemetry.io/otel/codes"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

type mockLiveAgent struct {
	agent.Agent
	runLiveFn func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
}

func (m *mockLiveAgent) RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
	return m.runLiveFn(ctx)
}

type dummyLiveSession struct{}

func (d *dummyLiveSession) Send(req agent.LiveRequest) error { return nil }
func (d *dummyLiveSession) Close() error                     { return nil }

func newRunLiveTestRunner(
	t *testing.T,
	sessionID string,
	sequence func(agent.InvocationContext) iter.Seq2[*session.Event, error],
) (*Runner, session.Service) {
	t.Helper()

	const appName, userID = "testApp", "testUser"
	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	}); err != nil {
		t.Fatal(err)
	}

	testAgent := must(agent.New(agent.Config{Name: "test_agent"}))
	r, err := New(Config{
		AppName: appName,
		Agent: &mockLiveAgent{
			Agent: testAgent,
			runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				return &dummyLiveSession{}, sequence(ctx), nil
			},
		},
		SessionService: sessionService,
	})
	if err != nil {
		t.Fatal(err)
	}
	return r, sessionService
}

func getRunLiveTestEvents(t *testing.T, sessionService session.Service, sessionID string) session.Events {
	t.Helper()
	getResp, err := sessionService.Get(t.Context(), &session.GetRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatal(err)
	}
	return getResp.Session.Events()
}

func TestRunner_RunLive_NilEventYieldedTerminatesRun(t *testing.T) {
	forEachTraceSchema(t, func(t *testing.T) {
		_, exp := newInvocationTraceExporter(t)
		ctx := t.Context()
		appName, userID, sessionID := "testApp", "testUser", "testSessionNilFlood"

		sessionService := session.InMemoryService()
		_, err := sessionService.Create(ctx, &session.CreateRequest{
			AppName:   appName,
			UserID:    userID,
			SessionID: sessionID,
		})
		if err != nil {
			t.Fatal(err)
		}

		testAgent := must(agent.New(agent.Config{Name: "nil_flood"}))
		mockLive := &mockLiveAgent{
			Agent: testAgent,
			runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				return &dummyLiveSession{}, func(yield func(*session.Event, error) bool) {
					for {
						if !yield(nil, nil) {
							return
						}
					}
				}, nil
			},
		}

		r, err := New(Config{
			AppName:        appName,
			Agent:          mockLive,
			SessionService: sessionService,
		})
		if err != nil {
			t.Fatal(err)
		}

		_, iter, err := r.RunLive(ctx, userID, sessionID, agent.LiveRunConfig{})
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}

		type result struct {
			err        error
			iterations int
		}
		done := make(chan result, 1)
		go func() {
			got := result{}
			for _, err := range iter {
				got.err = err
				got.iterations++
				break
			}
			done <- got
		}()

		select {
		case got := <-done:
			if got.iterations != 1 {
				t.Fatalf("RunLive() iterations = %d, want 1", got.iterations)
			}
			if got.err == nil {
				t.Fatal("RunLive() yielded no error for a nil event")
			}
			if !strings.Contains(got.err.Error(), "nil_flood") {
				t.Fatalf("RunLive() error = %v, want the agent name", got.err)
			}
		case <-time.After(time.Second):
			t.Fatal("RunLive() did not terminate after a nil event")
		}
		if got := invocationSpan(t, exp).Status.Code; got != codes.Error {
			t.Errorf("invocation span status = %v, want Error", got)
		}
	})
}

// TestRunner_RunLive_StampsEventsYieldedWithoutTimestamp checks that RunLive
// stores an event built as a struct literal with the run's current time. That
// holds when the live agent yielded the event, when a plugin returned a copy of
// it, which inherits the timestamp the runner stamped on the original before
// the plugin ran, and when a plugin overwrote it in place. An event that
// already carries a timestamp keeps it.
func TestRunner_RunLive_StampsEventsYieldedWithoutTimestamp(t *testing.T) {
	runTime := time.Date(2026, time.March, 2, 10, 0, 0, 0, time.UTC)
	ownTime := time.Date(2026, time.March, 1, 9, 0, 0, 0, time.UTC)
	tests := []struct {
		name string
		// own is the timestamp the live agent gives its event; zero means none.
		own time.Time
		// replace makes a plugin swap the agent's event for a struct literal
		// copy with no timestamp of its own. The copy takes the original's,
		// which the runner stamped before the plugin ran.
		replace bool
		// rewrite makes a plugin overwrite the event in place with such a
		// copy and return nil.
		rewrite bool
		want    time.Time
	}{
		{name: "agent event", want: runTime},
		{name: "plugin replacement", replace: true, want: runTime},
		{name: "plugin rewrites in place", rewrite: true, want: runTime},
		{name: "own timestamp", own: ownTime, want: ownTime},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			const appName, userID, sessionID = "testApp", "testUser", "testSession"
			ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return runTime })
			sessionService := session.InMemoryService()
			if _, err := sessionService.Create(ctx, &session.CreateRequest{
				AppName:   appName,
				UserID:    userID,
				SessionID: sessionID,
			}); err != nil {
				t.Fatal(err)
			}
			// Plugins see the event as it will be stored, timestamp included.
			sawUnstamped := false
			p, err := plugin.New(plugin.Config{
				Name: "observe_and_replace",
				OnEventCallback: func(_ agent.InvocationContext, ev *session.Event) (*session.Event, error) {
					sawUnstamped = sawUnstamped || ev.Timestamp.IsZero()
					if tt.rewrite {
						*ev = session.Event{Author: ev.Author, LLMResponse: ev.LLMResponse}
						return nil, nil
					}
					if !tt.replace {
						return nil, nil
					}
					return &session.Event{Author: ev.Author, LLMResponse: ev.LLMResponse}, nil
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			r, err := New(Config{
				AppName: appName,
				Agent: &mockLiveAgent{
					Agent: must(agent.New(agent.Config{Name: "test_agent"})),
					runLiveFn: func(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
						return &dummyLiveSession{}, func(yield func(*session.Event, error) bool) {
							yield(&session.Event{
								Author:      "test_agent",
								Timestamp:   tt.own,
								LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("reply", genai.RoleModel)},
							}, nil)
						}, nil
					},
				},
				SessionService: sessionService,
				PluginConfig:   PluginConfig{Plugins: []*plugin.Plugin{p}},
			})
			if err != nil {
				t.Fatal(err)
			}

			_, stream, err := r.RunLive(ctx, userID, sessionID, agent.LiveRunConfig{})
			if err != nil {
				t.Fatalf("RunLive() error = %v", err)
			}
			for _, err := range stream {
				if err != nil {
					t.Fatal(err)
				}
			}

			var sawReply bool
			for ev := range getRunLiveTestEvents(t, sessionService, sessionID).All() {
				if ev.Author != "test_agent" {
					continue
				}
				sawReply = true
				if !ev.Timestamp.Equal(tt.want) {
					t.Errorf("stored event has timestamp %v, want %v", ev.Timestamp, tt.want)
				}
			}
			if !sawReply {
				t.Fatal("no event from the live agent was stored")
			}
			if sawUnstamped {
				t.Error("OnEventCallback saw the live agent's event with a zero timestamp")
			}
		})
	}
}

// TestRunner_RunLive_PluginReplacementKeepsEventIdentity checks that RunLive
// streams and stores an OnEvent plugin's replacement with the original event's
// ID, invocation ID, timestamp and author, and with the replacement's content
// and custom metadata. The agent gives its event a timestamp different from the
// run's time and the plugin's.
func TestRunner_RunLive_PluginReplacementKeepsEventIdentity(t *testing.T) {
	const appName, userID, sessionID = "testApp", "testUser", "testSession"
	runTime := time.Date(2026, time.March, 2, 10, 0, 0, 0, time.UTC)
	agentTime := time.Date(2026, time.March, 1, 9, 0, 0, 0, time.UTC)
	ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return runTime })
	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(ctx, &session.CreateRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	}); err != nil {
		t.Fatal(err)
	}
	var originalInvocationID string
	p, err := plugin.New(plugin.Config{
		Name: "replace",
		OnEventCallback: func(_ agent.InvocationContext, ev *session.Event) (*session.Event, error) {
			originalInvocationID = ev.InvocationID
			return &session.Event{
				ID:           "plugin-id",
				InvocationID: "plugin-invocation",
				Timestamp:    time.Date(2026, time.March, 3, 11, 0, 0, 0, time.UTC),
				LLMResponse: model.LLMResponse{
					Content:        genai.NewContentFromText("replaced", genai.RoleModel),
					CustomMetadata: map[string]any{"modified": true},
				},
			}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := New(Config{
		AppName: appName,
		Agent: &mockLiveAgent{
			Agent: must(agent.New(agent.Config{Name: "test_agent"})),
			runLiveFn: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				return &dummyLiveSession{}, func(yield func(*session.Event, error) bool) {
					yield(&session.Event{
						ID:           "agent-event",
						InvocationID: ic.InvocationID(),
						Timestamp:    agentTime,
						Author:       "test_agent",
						LLMResponse:  model.LLMResponse{Content: genai.NewContentFromText("reply", genai.RoleModel)},
					}, nil)
				}, nil
			},
		},
		SessionService: sessionService,
		PluginConfig:   PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatal(err)
	}

	_, stream, err := r.RunLive(ctx, userID, sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}
	var streamed []*session.Event
	for ev, err := range stream {
		if err != nil {
			t.Fatal(err)
		}
		streamed = append(streamed, ev)
	}
	stored := slices.Collect(getRunLiveTestEvents(t, sessionService, sessionID).All())
	if originalInvocationID == "" {
		t.Fatal("the plugin never saw the live agent's event")
	}

	want := []*session.Event{{
		ID:           "agent-event",
		InvocationID: originalInvocationID,
		Timestamp:    agentTime,
		Author:       "test_agent",
		LLMResponse: model.LLMResponse{
			Content:        genai.NewContentFromText("replaced", genai.RoleModel),
			CustomMetadata: map[string]any{"modified": true},
		},
	}}
	opts := cmpopts.IgnoreFields(session.Event{}, "Actions")
	if diff := cmp.Diff(want, streamed, opts); diff != "" {
		t.Errorf("streamed events mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(want, stored, opts); diff != "" {
		t.Errorf("stored events mismatch (-want +got):\n%s", diff)
	}
}

func TestRunner_RunLive_Callbacks(t *testing.T) {
	ctx := t.Context()
	appName, userID, sessionID := "testApp", "testUser", "testSession"

	sessionService := session.InMemoryService()
	_, err := sessionService.Create(ctx, &session.CreateRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatal(err)
	}

	var beforeRunCalled, afterRunCalled bool

	p, err := plugin.New(plugin.Config{
		Name: "test_plugin",
		BeforeRunCallback: func(ctx agent.InvocationContext) (*genai.Content, error) {
			beforeRunCalled = true
			return nil, nil
		},
		AfterRunCallback: func(ctx agent.InvocationContext) {
			afterRunCalled = true
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	testAgent := must(agent.New(agent.Config{Name: "test_agent"}))
	mockLive := &mockLiveAgent{
		Agent: testAgent,
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			return &dummyLiveSession{}, func(yield func(*session.Event, error) bool) {
				yield(session.NewEvent(ctx, ctx.InvocationID()), nil)
			}, nil
		},
	}

	r, err := New(Config{
		AppName:        appName,
		Agent:          mockLive,
		SessionService: sessionService,
		PluginConfig: PluginConfig{
			Plugins: []*plugin.Plugin{p},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	sess, iter, err := r.RunLive(ctx, userID, sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	if sess == nil {
		t.Fatal("expected LiveSession to be returned")
	}

	if !beforeRunCalled {
		t.Error("BeforeRunCallback was not called before starting RunLive")
	}

	if afterRunCalled {
		t.Error("AfterRunCallback should not be called until iterator is consumed")
	}

	for _, err := range iter {
		if err != nil {
			t.Fatal(err)
		}
	}

	if !afterRunCalled {
		t.Error("AfterRunCallback was not called after iterator was consumed")
	}
}

func TestRunner_RunLive_EarlyExit(t *testing.T) {
	ctx := t.Context()
	appName, userID, sessionID := "testApp", "testUser", "testSession2"

	sessionService := session.InMemoryService()
	_, err := sessionService.Create(ctx, &session.CreateRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatal(err)
	}

	expectedContent := genai.NewContentFromText("early exit content", "")

	p, err := plugin.New(plugin.Config{
		Name: "test_plugin",
		BeforeRunCallback: func(ctx agent.InvocationContext) (*genai.Content, error) {
			return expectedContent, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	testAgent := must(agent.New(agent.Config{Name: "test_agent"}))
	var runLiveCalled bool
	mockLive := &mockLiveAgent{
		Agent: testAgent,
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			runLiveCalled = true
			return &dummyLiveSession{}, func(yield func(*session.Event, error) bool) {}, nil
		},
	}

	r, err := New(Config{
		AppName:        appName,
		Agent:          mockLive,
		SessionService: sessionService,
		PluginConfig: PluginConfig{
			Plugins: []*plugin.Plugin{p},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	sess, iter, err := r.RunLive(ctx, userID, sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	if runLiveCalled {
		t.Error("RunLive should not have been called on the agent due to early exit")
	}

	var events []*session.Event
	for ev, err := range iter {
		if err != nil {
			t.Fatal(err)
		}
		events = append(events, ev)
	}

	if len(events) != 1 {
		t.Fatalf("expected 1 event, got %d", len(events))
	}

	if events[0].LLMResponse.Content != expectedContent {
		t.Errorf("expected content %v, got %v", expectedContent, events[0].LLMResponse.Content)
	}

	err = sess.Send(agent.LiveRequest{})
	if err == nil || !strings.Contains(err.Error(), "session is closed") {
		t.Errorf("expected error 'session is closed' when sending to early exited session, got %v", err)
	}
	if err := sess.Close(); err != nil {
		t.Errorf("Close() failed: %v", err)
	}
}

// TestRunner_RunLive_EarlyExitRunsOnEventAndAfterRun pins that a BeforeRun
// reply on the live path goes through the same plugin hooks as on Run: OnEvent
// sees it before it is stored and yielded, and AfterRun closes the run.
// adk-python runs a live agent through Runner._exec_with_plugin, which sends
// the reply through _process_and_append_event and then runs after_run
// (runners.py).
func TestRunner_RunLive_EarlyExitRunsOnEventAndAfterRun(t *testing.T) {
	ctx := t.Context()
	appName, userID, sessionID := "testApp", "testUser", "testSession"

	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(ctx, &session.CreateRequest{AppName: appName, UserID: userID, SessionID: sessionID}); err != nil {
		t.Fatal(err)
	}

	cachedReply := genai.NewContentFromText("cached answer", genai.RoleModel)
	redactedReply := genai.NewContentFromText("redacted answer", genai.RoleModel)
	onEventCalls, afterRunCalls := 0, 0
	p, err := plugin.New(plugin.Config{
		Name: "cache",
		BeforeRunCallback: func(agent.InvocationContext) (*genai.Content, error) {
			return cachedReply, nil
		},
		OnEventCallback: func(_ agent.InvocationContext, ev *session.Event) (*session.Event, error) {
			onEventCalls++
			modified := *ev
			modified.Content = redactedReply
			return &modified, nil
		},
		AfterRunCallback: func(agent.InvocationContext) {
			afterRunCalls++
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	mockLive := &mockLiveAgent{
		Agent: must(agent.New(agent.Config{Name: "test_agent"})),
		runLiveFn: func(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			t.Error("the agent ran although BeforeRun replied")
			return &dummyLiveSession{}, func(func(*session.Event, error) bool) {}, nil
		},
	}
	r, err := New(Config{
		AppName:        appName,
		Agent:          mockLive,
		SessionService: sessionService,
		PluginConfig:   PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatal(err)
	}

	_, events, err := r.RunLive(ctx, userID, sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	var got []*session.Event
	for ev, err := range events {
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, ev)
	}

	if onEventCalls != 1 {
		t.Errorf("OnEvent calls = %d, want 1", onEventCalls)
	}
	if afterRunCalls != 1 {
		t.Errorf("AfterRun calls = %d, want 1", afterRunCalls)
	}
	if len(got) != 1 {
		t.Fatalf("yielded %d events, want 1", len(got))
	}
	if diff := cmp.Diff(redactedReply, got[0].Content); diff != "" {
		t.Errorf("yielded reply mismatch (-want +got):\n%s", diff)
	}
	resp, err := sessionService.Get(ctx, &session.GetRequest{AppName: appName, UserID: userID, SessionID: sessionID})
	if err != nil {
		t.Fatal(err)
	}
	if n := resp.Session.Events().Len(); n != 1 {
		t.Fatalf("stored %d events, want 1", n)
	}
	if diff := cmp.Diff(redactedReply, resp.Session.Events().At(0).Content); diff != "" {
		t.Errorf("stored reply mismatch (-want +got):\n%s", diff)
	}
}

func TestRunner_RunLive_ChronologicalBuffering(t *testing.T) {
	ctx := t.Context()
	appName, userID, sessionID := "testApp", "testUser", "testSession3"

	sessionService := session.InMemoryService()
	_, err := sessionService.Create(ctx, &session.CreateRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatal(err)
	}

	testAgent := must(agent.New(agent.Config{Name: "test_agent"}))
	mockLive := &mockLiveAgent{
		Agent: testAgent,
		runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			return &dummyLiveSession{}, func(yield func(*session.Event, error) bool) {
				// 1. Partial Transcription
				ev1 := session.NewEvent(ctx, ctx.InvocationID())
				ev1.LLMResponse.Partial = true
				ev1.LLMResponse.OutputTranscription = &genai.Transcription{Text: "Hello"}
				if !yield(ev1, nil) {
					return
				}

				// 2. Function Call (happening during transcription)
				ev2 := session.NewEvent(ctx, ctx.InvocationID())
				ev2.LLMResponse.Content = &genai.Content{
					Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "test_func"}}},
				}
				if !yield(ev2, nil) {
					return
				}

				// 3. Final Transcription
				ev3 := session.NewEvent(ctx, ctx.InvocationID())
				ev3.LLMResponse.OutputTranscription = &genai.Transcription{Text: "Hello there."}
				if !yield(ev3, nil) {
					return
				}
			}, nil
		},
	}

	r, err := New(Config{
		AppName:        appName,
		Agent:          mockLive,
		SessionService: sessionService,
	})
	if err != nil {
		t.Fatal(err)
	}

	_, iter, err := r.RunLive(ctx, userID, sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}

	// Consume iterator to execute everything
	for _, err := range iter {
		if err != nil {
			t.Fatal(err)
		}
	}

	// Verify Session History
	getResp, err := sessionService.Get(ctx, &session.GetRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatal(err)
	}

	events := getResp.Session.Events()
	// We expect 2 saved events: Final Transcription first, Function Call second.
	// (Partial Transcription is not saved).
	if events.Len() != 2 {
		t.Fatalf("expected 2 saved events in session, got %d", events.Len())
	}

	// First saved event should be the final transcription
	if events.At(0).LLMResponse.OutputTranscription == nil {
		t.Errorf("expected first saved event to be transcription, but got %v", events.At(0))
	}

	if events.At(0).LLMResponse.OutputTranscription.Text != "Hello there." {
		t.Errorf("expected first saved event to be transcription with text: %q, got: %q", "Hello there.", events.At(0).LLMResponse.OutputTranscription.Text)
	}

	// Second saved event should be the function call
	if events.At(1).LLMResponse.Content == nil || events.At(1).LLMResponse.Content.Parts[0].FunctionCall == nil {
		t.Errorf("expected second saved event to be function call, but got %v", events.At(1))
	}
}

func TestRunner_RunLive_FlushesBufferedEventsAtEOF(t *testing.T) {
	const sessionID = "testSessionBufferedEOF"
	var bufferedCall *session.Event
	r, sessionService := newRunLiveTestRunner(t, sessionID, func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			partial := session.NewEvent(ctx, ctx.InvocationID())
			partial.LLMResponse.Partial = true
			partial.LLMResponse.InputTranscription = &genai.Transcription{Text: "book me a "}
			if !yield(partial, nil) {
				return
			}

			bufferedCall = session.NewEvent(ctx, ctx.InvocationID())
			bufferedCall.LLMResponse.Content = &genai.Content{
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "book_flight"}}},
			}
			yield(bufferedCall, nil)
		}
	})

	_, stream, err := r.RunLive(t.Context(), "testUser", sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}

	var received []*session.Event
	for event, err := range stream {
		if err != nil {
			t.Fatal(err)
		}
		if event == bufferedCall {
			if got := getRunLiveTestEvents(t, sessionService, sessionID).Len(); got != 1 {
				t.Fatalf("persisted events while yielding buffered call = %d, want 1", got)
			}
		}
		received = append(received, event)
	}

	if len(received) != 2 {
		t.Fatalf("RunLive() yielded %d events, want partial transcription and buffered call", len(received))
	}
	if received[1] != bufferedCall {
		t.Fatal("RunLive() second event is not the buffered function call")
	}

	events := getRunLiveTestEvents(t, sessionService, sessionID)
	if got := events.Len(); got != 1 {
		t.Fatalf("persisted events after EOF = %d, want 1", got)
	}
	content := events.At(0).LLMResponse.Content
	if content == nil || len(content.Parts) != 1 || content.Parts[0].FunctionCall == nil || content.Parts[0].FunctionCall.Name != "book_flight" {
		t.Fatal("persisted event does not contain the expected function call")
	}
}

func TestRunner_RunLive_DoesNotFlushBufferedEventsAfterConsumerStops(t *testing.T) {
	const sessionID = "testSessionBufferedStop"
	var upstreamSawStop bool
	r, sessionService := newRunLiveTestRunner(t, sessionID, func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			partial := session.NewEvent(ctx, ctx.InvocationID())
			partial.LLMResponse.Partial = true
			partial.LLMResponse.InputTranscription = &genai.Transcription{Text: "book me a "}
			if !yield(partial, nil) {
				return
			}

			call := session.NewEvent(ctx, ctx.InvocationID())
			call.LLMResponse.Content = &genai.Content{
				Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "book_flight"}}},
			}
			if !yield(call, nil) {
				return
			}

			continuedPartial := session.NewEvent(ctx, ctx.InvocationID())
			continuedPartial.LLMResponse.Partial = true
			continuedPartial.LLMResponse.InputTranscription = &genai.Transcription{Text: "book me a flight"}
			if !yield(continuedPartial, nil) {
				upstreamSawStop = true
			}
		}
	})

	_, stream, err := r.RunLive(t.Context(), "testUser", sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}

	yieldCalls := 0
	stream(func(_ *session.Event, err error) bool {
		if err != nil {
			t.Fatal(err)
		}
		yieldCalls++
		return yieldCalls < 2
	})

	if yieldCalls != 2 {
		t.Fatalf("downstream yield calls = %d, want 2", yieldCalls)
	}
	if !upstreamSawStop {
		t.Fatal("upstream iterator did not observe the downstream stop")
	}
	if got := getRunLiveTestEvents(t, sessionService, sessionID).Len(); got != 0 {
		t.Fatalf("persisted events after consumer stop = %d, want 0", got)
	}
}

type failingLiveAppendService struct {
	session.Service
	failID string
	err    error
}

func (s *failingLiveAppendService) AppendEvent(ctx context.Context, sess session.Session, event *session.Event) error {
	if event.ID == s.failID {
		return s.err
	}
	return s.Service.AppendEvent(ctx, sess, event)
}

// contextBoundLiveAppendService models database and VertexAI writes, which
// honor cancellation instead of ignoring it like the in-memory service.
type contextBoundLiveAppendService struct {
	session.Service
}

func (s *contextBoundLiveAppendService) AppendEvent(ctx context.Context, sess session.Session, event *session.Event) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return s.Service.AppendEvent(ctx, sess, event)
}

func TestRunner_RunLive_BufferedEventExits(t *testing.T) {
	for _, tc := range []struct {
		name        string
		nilEvent    bool
		cancelRun   bool
		failAppend  bool
		stopOnError bool
		stopOnCall  bool
		wantIDs     []string
		wantSaved   []string
		wantErrors  int
	}{
		{name: "cancelled context preserves buffered events", cancelRun: true, wantIDs: []string{"partial", "later", "call", "response"}, wantSaved: []string{"later", "call", "response"}, wantErrors: 1},
		{name: "cancelled context consumer stops on error", cancelRun: true, stopOnError: true, wantIDs: []string{"partial", "later"}, wantSaved: []string{"later"}, wantErrors: 1},
		{name: "cancelled context consumer stops during flush", cancelRun: true, stopOnCall: true, wantIDs: []string{"partial", "later", "call"}, wantSaved: []string{"later", "call"}, wantErrors: 1},
		{name: "EOF preserves order and timestamps", wantIDs: []string{"partial", "later", "call", "response"}, wantSaved: []string{"later", "call", "response"}},
		{name: "nil event reports dropped buffer", nilEvent: true, wantIDs: []string{"partial", "later"}, wantSaved: []string{"later"}, wantErrors: 1},
		{name: "nil event consumer stops", nilEvent: true, stopOnError: true, wantIDs: []string{"partial", "later"}, wantSaved: []string{"later"}, wantErrors: 1},
		{name: "append failure continues flush", failAppend: true, wantIDs: []string{"partial", "later", "response"}, wantSaved: []string{"later", "response"}, wantErrors: 1},
		{name: "append failure consumer stops", failAppend: true, stopOnError: true, wantIDs: []string{"partial", "later"}, wantSaved: []string{"later"}, wantErrors: 1},
		{name: "consumer stops during flush", stopOnCall: true, wantIDs: []string{"partial", "later", "call"}, wantSaved: []string{"later", "call"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const sessionID = "bufferedExits"
			runCtx, cancel := context.WithCancel(t.Context())
			defer cancel()
			start := time.Date(2026, time.September, 1, 0, 0, 0, 0, time.UTC)
			timestamps := map[string]time.Time{
				"partial": start, "call": start.Add(time.Second),
				"response": start.Add(2 * time.Second), "later": start.Add(3 * time.Second),
			}
			r, service := newRunLiveTestRunner(t, sessionID, func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					partial := session.NewEvent(ctx, ctx.InvocationID())
					partial.ID = "partial"
					partial.LLMResponse.Partial = true
					partial.LLMResponse.InputTranscription = &genai.Transcription{Text: "book a "}
					call := session.NewEvent(ctx, ctx.InvocationID())
					call.ID = "call"
					call.LLMResponse.Content = &genai.Content{Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "book_flight"}}}}
					response := session.NewEvent(ctx, ctx.InvocationID())
					response.ID = "response"
					response.LLMResponse.Content = &genai.Content{Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{Name: "book_flight", Response: map[string]any{"ok": true}}}}}
					later := session.NewEvent(ctx, ctx.InvocationID())
					later.ID = "later"
					later.LLMResponse.Content = genai.NewContentFromText("unrelated message", genai.RoleModel)
					for _, event := range []*session.Event{partial, call, response, later} {
						event.Timestamp = timestamps[event.ID]
						if !yield(event, nil) {
							return
						}
					}
					if tc.cancelRun {
						// The live producer reports cancellation before closing its iterator.
						cancel()
						yield(nil, runCtx.Err())
						return
					}
					if tc.nilEvent && yield(nil, nil) {
						t.Error("runner continued upstream after nil event")
					}
				}
			})
			r.sessionService = &contextBoundLiveAppendService{Service: service}
			appendErr := errors.New("session storage unavailable")
			if tc.failAppend {
				r.sessionService = &failingLiveAppendService{Service: service, failID: "call", err: appendErr}
			}
			_, stream, err := r.RunLive(runCtx, "testUser", sessionID, agent.LiveRunConfig{})
			if err != nil {
				t.Fatal(err)
			}
			var gotIDs []string
			errorCount := 0
			stopped := false
			stream(func(event *session.Event, err error) bool {
				if stopped {
					t.Fatal("runner yielded after consumer stopped")
				}
				if err != nil {
					errorCount++
					if event != nil {
						t.Errorf("failed event was yielded as successful: %v", event.ID)
					}
					if tc.nilEvent {
						for _, part := range []string{"nil event", "discarded buffered event IDs", "call", "response"} {
							if !strings.Contains(err.Error(), part) {
								t.Errorf("error %q does not identify %q", err, part)
							}
						}
					} else if tc.cancelRun {
						if !errors.Is(err, context.Canceled) {
							t.Errorf("error = %v, want context cancellation", err)
						}
					} else if !errors.Is(err, appendErr) {
						t.Errorf("error = %v, want wrapped append error", err)
					}
					stopped = tc.stopOnError
					return !stopped
				}
				gotIDs = append(gotIDs, event.ID)
				if !event.Timestamp.Equal(timestamps[event.ID]) {
					t.Errorf("timestamp changed for yielded event %s", event.ID)
				}
				if !event.Partial {
					saved := getRunLiveTestEvents(t, service, sessionID)
					if saved.Len() == 0 || saved.At(saved.Len()-1).ID != event.ID {
						t.Errorf("event %s was yielded before it was saved", event.ID)
					}
				}
				stopped = tc.stopOnCall && event.ID == "call"
				return !stopped
			})
			if !slices.Equal(gotIDs, tc.wantIDs) {
				t.Errorf("yielded IDs = %v, want %v", gotIDs, tc.wantIDs)
			}
			if errorCount != tc.wantErrors {
				t.Errorf("errors = %d, want %d", errorCount, tc.wantErrors)
			}
			saved := getRunLiveTestEvents(t, service, sessionID)
			var savedIDs []string
			for i := range saved.Len() {
				event := saved.At(i)
				savedIDs = append(savedIDs, event.ID)
				if !event.Timestamp.Equal(timestamps[event.ID]) {
					t.Errorf("timestamp changed for saved event %s", event.ID)
				}
			}
			if !slices.Equal(savedIDs, tc.wantSaved) {
				t.Errorf("saved IDs = %v, want %v", savedIDs, tc.wantSaved)
			}
		})
	}
}

type recordingLiveSession struct {
	dummyLiveSession
	requests []agent.LiveRequest
}

func (s *recordingLiveSession) Send(req agent.LiveRequest) error {
	s.requests = append(s.requests, req)
	return nil
}

func TestRunner_RunLive_SendDropsNilParts(t *testing.T) {
	text := &genai.Part{Text: "hi"}
	text2 := &genai.Part{Text: "there"}
	funcResp := &genai.Part{FunctionResponse: &genai.FunctionResponse{Name: "book_flight"}}
	blob := &genai.Blob{MIMEType: "audio/pcm", Data: []byte{0x00, 0x01}}
	for _, tc := range []struct {
		name          string
		parts         []*genai.Part
		realtimeInput any
		wantParts     []*genai.Part
		wantSaved     bool
		wantNoCopy    bool
	}{
		{name: "nil before text", parts: []*genai.Part{nil, text}, wantParts: []*genai.Part{text}, wantSaved: true},
		{name: "nil after text", parts: []*genai.Part{text, nil}, wantParts: []*genai.Part{text}, wantSaved: true},
		{name: "nil between texts", parts: []*genai.Part{text, nil, text2}, wantParts: []*genai.Part{text, text2}, wantSaved: true},
		{name: "nil after function response", parts: []*genai.Part{funcResp, nil}, wantParts: []*genai.Part{funcResp}},
		{name: "only nil", parts: []*genai.Part{nil, nil}},
		{name: "nil with realtime input", parts: []*genai.Part{nil, text}, realtimeInput: blob, wantParts: []*genai.Part{text}, wantSaved: true},
		{name: "no nil", parts: []*genai.Part{text}, wantParts: []*genai.Part{text}, wantSaved: true, wantNoCopy: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const sessionID = "testSessionNilParts"
			sessionService := session.InMemoryService()
			if _, err := sessionService.Create(t.Context(), &session.CreateRequest{
				AppName:   "testApp",
				UserID:    "testUser",
				SessionID: sessionID,
			}); err != nil {
				t.Fatal(err)
			}
			agentSess := &recordingLiveSession{}
			r, err := New(Config{
				AppName: "testApp",
				Agent: &mockLiveAgent{
					Agent: must(agent.New(agent.Config{Name: "test_agent"})),
					runLiveFn: func(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
						return agentSess, func(func(*session.Event, error) bool) {}, nil
					},
				},
				SessionService: sessionService,
			})
			if err != nil {
				t.Fatal(err)
			}
			sess, _, err := r.RunLive(t.Context(), "testUser", sessionID, agent.LiveRunConfig{})
			if err != nil {
				t.Fatalf("RunLive failed: %v", err)
			}

			content := &genai.Content{Role: genai.RoleUser, Parts: slices.Clone(tc.parts)}
			if err := sess.Send(agent.LiveRequest{Content: content, RealtimeInput: tc.realtimeInput}); err != nil {
				t.Fatalf("Send() error = %v", err)
			}
			if !slices.Equal(content.Parts, tc.parts) {
				t.Error("Send() modified the caller's content")
			}
			want := &genai.Content{Role: genai.RoleUser, Parts: tc.wantParts}
			if len(agentSess.requests) != 1 {
				t.Fatalf("forwarded requests = %d, want 1", len(agentSess.requests))
			}
			if diff := cmp.Diff(want, agentSess.requests[0].Content, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("forwarded content mismatch (-want +got):\n%s", diff)
			}
			if agentSess.requests[0].RealtimeInput != tc.realtimeInput {
				t.Errorf("forwarded RealtimeInput = %T, want %T", agentSess.requests[0].RealtimeInput, tc.realtimeInput)
			}
			if tc.wantNoCopy && agentSess.requests[0].Content != content {
				t.Error("Send() copied a request without nil parts")
			}
			events := getRunLiveTestEvents(t, sessionService, sessionID)
			if !tc.wantSaved {
				if events.Len() != 0 {
					t.Errorf("saved events = %d, want 0", events.Len())
				}
				return
			}
			if events.Len() != 1 {
				t.Fatalf("saved events = %d, want 1", events.Len())
			}
			if diff := cmp.Diff(want, events.At(0).LLMResponse.Content); diff != "" {
				t.Errorf("saved content mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestRunner_RunLive_SendRejectsUserFunctionCall checks that Send refuses
// content with a function call without forwarding it, the realtime input sent
// with it, or storing an event, and that the session takes the next request.
func TestRunner_RunLive_SendRejectsUserFunctionCall(t *testing.T) {
	const sessionID = "testSessionUserFunctionCall"
	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: sessionID,
	}); err != nil {
		t.Fatal(err)
	}
	agentSess := &recordingLiveSession{}
	r, err := New(Config{
		AppName: "testApp",
		Agent: &mockLiveAgent{
			Agent: must(agent.New(agent.Config{Name: "test_agent"})),
			runLiveFn: func(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				return agentSess, func(func(*session.Event, error) bool) {}, nil
			},
		},
		SessionService: sessionService,
	})
	if err != nil {
		t.Fatal(err)
	}
	sess, _, err := r.RunLive(t.Context(), "testUser", sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}

	content := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
		genai.NewPartFromText("hi"),
		{FunctionCall: &genai.FunctionCall{Name: "some_tool"}},
	}}
	blob := &genai.Blob{MIMEType: "audio/pcm", Data: []byte{0x00, 0x01}}
	err = sess.Send(agent.LiveRequest{Content: content, RealtimeInput: blob})

	if err == nil || err.Error() != "user message cannot contain function calls" {
		t.Errorf("Send() error = %v, want %q", err, "user message cannot contain function calls")
	}
	if len(agentSess.requests) != 0 {
		t.Errorf("forwarded requests = %d, want 0", len(agentSess.requests))
	}
	if n := getRunLiveTestEvents(t, sessionService, sessionID).Len(); n != 0 {
		t.Errorf("saved events = %d, want 0", n)
	}

	next := genai.NewContentFromText("next", genai.RoleUser)
	if err := sess.Send(agent.LiveRequest{Content: next}); err != nil {
		t.Fatalf("Send() after the rejected request error = %v, want nil", err)
	}
	if len(agentSess.requests) != 1 {
		t.Fatalf("forwarded requests after the next send = %d, want 1", len(agentSess.requests))
	}
	if got := agentSess.requests[0]; got.Content != next || got.RealtimeInput != nil {
		t.Errorf("forwarded request = {Content: %v, RealtimeInput: %v}, want only the next content", got.Content, got.RealtimeInput)
	}
	if n := getRunLiveTestEvents(t, sessionService, sessionID).Len(); n != 1 {
		t.Errorf("saved events after the next send = %d, want 1", n)
	}
}

// TestRunner_RunLive_EventWithNilPart guards that the live runner's event loop
// and hasInlineData check skip a nil part on model response events instead of
// panicking, breaking early, or misclassifying parts.
func TestRunner_RunLive_EventWithNilPart(t *testing.T) {
	t.Run("nil before text part is yielded and saved", func(t *testing.T) {
		const sessionID = "testSessionEventNilText"
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{nil, genai.NewPartFromText("hello")},
				},
			},
		}
		r, sessionService := newRunLiveTestRunner(t, sessionID, func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				yield(ev, nil)
			}
		})
		_, eventSeq, err := r.RunLive(t.Context(), "testUser", sessionID, agent.LiveRunConfig{})
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		var count int
		for gotEv, err := range eventSeq {
			if err != nil {
				t.Fatalf("eventSeq error = %v", err)
			}
			if gotEv != nil {
				count++
			}
		}
		if count != 1 {
			t.Errorf("got %d events, want 1", count)
		}
		if n := getRunLiveTestEvents(t, sessionService, sessionID).Len(); n != 1 {
			t.Errorf("saved events = %d, want 1", n)
		}
	})

	t.Run("nil before function call during transcription is held back and saved after final transcription", func(t *testing.T) {
		const sessionID = "testSessionEventNilToolCall"
		r, sessionService := newRunLiveTestRunner(t, sessionID, func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev1 := session.NewEvent(ctx, ctx.InvocationID())
				ev1.LLMResponse.Partial = true
				ev1.LLMResponse.OutputTranscription = &genai.Transcription{Text: "calculating "}
				if !yield(ev1, nil) {
					return
				}

				ev2 := session.NewEvent(ctx, ctx.InvocationID())
				ev2.LLMResponse.Content = &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{nil, {FunctionCall: &genai.FunctionCall{Name: "add"}}},
				}
				if !yield(ev2, nil) {
					return
				}

				ev3 := session.NewEvent(ctx, ctx.InvocationID())
				ev3.LLMResponse.OutputTranscription = &genai.Transcription{Text: "calculating result."}
				if !yield(ev3, nil) {
					return
				}
			}
		})
		_, eventSeq, err := r.RunLive(t.Context(), "testUser", sessionID, agent.LiveRunConfig{})
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		var count int
		for _, err := range eventSeq {
			if err != nil {
				t.Fatalf("eventSeq error = %v", err)
			}
			count++
		}
		if count != 3 {
			t.Errorf("got %d yielded events, want 3", count)
		}

		// In session history, partial transcription is not saved.
		// Final transcription must be saved first, and held-back tool call saved second.
		saved := getRunLiveTestEvents(t, sessionService, sessionID)
		if saved.Len() != 2 {
			t.Fatalf("saved events = %d, want 2", saved.Len())
		}
		if saved.At(0).LLMResponse.OutputTranscription == nil || saved.At(0).LLMResponse.OutputTranscription.Text != "calculating result." {
			t.Errorf("first saved event want final transcription, got: %v", saved.At(0))
		}
		if saved.At(1).LLMResponse.Content == nil || len(saved.At(1).LLMResponse.Content.Parts) < 2 || saved.At(1).LLMResponse.Content.Parts[1].FunctionCall == nil {
			t.Errorf("second saved event want tool call, got: %v", saved.At(1))
		}
	})

	t.Run("nil before inline data is yielded but not saved", func(t *testing.T) {
		const sessionID = "testSessionEventNilInlineData"
		blobPart := genai.NewPartFromBytes([]byte("pcm audio data"), "audio/pcm;rate=24000")
		ev := &session.Event{
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{nil, blobPart},
				},
			},
		}
		r, sessionService := newRunLiveTestRunner(t, sessionID, func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				yield(ev, nil)
			}
		})
		_, eventSeq, err := r.RunLive(t.Context(), "testUser", sessionID, agent.LiveRunConfig{})
		if err != nil {
			t.Fatalf("RunLive failed: %v", err)
		}
		var count int
		for gotEv, err := range eventSeq {
			if err != nil {
				t.Fatalf("eventSeq error = %v", err)
			}
			if gotEv != nil {
				count++
			}
		}
		if count != 1 {
			t.Errorf("got %d events, want 1", count)
		}
		// Events with InlineData should not be persisted to session history.
		if n := getRunLiveTestEvents(t, sessionService, sessionID).Len(); n != 0 {
			t.Errorf("saved events = %d, want 0", n)
		}
	})
}

func TestRunner_RunLive_ClonesLiveRunConfigBeforeReturning(t *testing.T) {
	const sessionID = "testRunLiveCloneConfig"

	var observedHandle string
	var observedModality genai.Modality
	r, _ := newRunLiveTestRunner(t, sessionID, func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			rc := runconfig.FromContext(ctx)
			if rc == nil || rc.Live == nil {
				t.Errorf("runconfig.FromContext(ctx).Live is nil")
				return
			}
			if rc.Live.SessionResumption != nil {
				observedHandle = rc.Live.SessionResumption.Handle
			}
			if len(rc.Live.ResponseModalities) > 0 {
				observedModality = rc.Live.ResponseModalities[0]
			}
		}
	})

	cfg := agent.LiveRunConfig{
		ResponseModalities: []genai.Modality{genai.ModalityAudio},
		SessionResumption:  &genai.SessionResumptionConfig{Handle: "caller-handle"},
	}
	sess, eventSeq, err := r.RunLive(t.Context(), "testUser", sessionID, cfg)
	if err != nil {
		t.Fatalf("RunLive failed: %v", err)
	}
	defer func() { _ = sess.Close() }()

	// Mutate caller's slices and pointers before iterating the event stream.
	cfg.ResponseModalities[0] = genai.ModalityText
	cfg.SessionResumption.Handle = "mutated-handle"

	for _, err := range eventSeq {
		if err != nil {
			t.Fatalf("eventSeq error = %v", err)
		}
	}

	if observedHandle != "caller-handle" {
		t.Errorf("observed SessionResumption.Handle = %q, want %q", observedHandle, "caller-handle")
	}
	if observedModality != genai.ModalityAudio {
		t.Errorf("observed ResponseModalities[0] = %q, want %q", observedModality, genai.ModalityAudio)
	}
}

func TestRunner_RunLive_SendNormalizesUserRole(t *testing.T) {
	const appName, userID, sessionID = "testApp", "testUser", "testSessionNormalizeRole"
	sendLive := func(t *testing.T, req agent.LiveRequest) (*Runner, agent.LiveRequest, *recordingModel, session.Service) {
		t.Helper()
		svc, agentSess, m := session.InMemoryService(), &recordingLiveSession{}, &recordingModel{}
		r, err := New(Config{
			AppName: appName, AutoCreateSession: true, SessionService: svc,
			Agent: &mockLiveAgent{
				Agent: must(llmagent.New(llmagent.Config{Name: "test_agent", Model: m})),
				runLiveFn: func(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
					return agentSess, func(func(*session.Event, error) bool) {}, nil
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		sess, _, err := r.RunLive(t.Context(), userID, sessionID, agent.LiveRunConfig{})
		if err != nil {
			t.Fatalf("RunLive() error = %v", err)
		}
		if err := sess.Send(req); err != nil {
			t.Fatalf("Send() error = %v", err)
		}
		if len(agentSess.requests) != 1 || (req.Content != nil && agentSess.requests[0].Content == nil) {
			t.Fatalf("forwarded requests = %d, want 1", len(agentSess.requests))
		}
		return r, agentSess.requests[0], m, svc
	}
	for _, tc := range []struct{ name, role string }{{"empty role", ""}, {"model role", genai.RoleModel}} {
		t.Run(tc.name, func(t *testing.T) {
			raw := &genai.Content{Role: tc.role, Parts: []*genai.Part{{Text: "hello from live"}}}
			r, forwarded, m, svc := sendLive(t, agent.LiveRequest{Content: raw})
			if raw.Role != tc.role {
				t.Errorf("caller Content.Role = %q, want unchanged %q", raw.Role, tc.role)
			}
			if forwarded.Content.Role != genai.RoleUser {
				t.Errorf("forwarded Content.Role = %q, want %q", forwarded.Content.Role, genai.RoleUser)
			}
			events := getRunLiveTestEvents(t, svc, sessionID)
			if events.Len() != 1 || events.At(0).Content == nil {
				t.Fatalf("saved events = %d, want 1 with Content", events.Len())
			}
			if ev := events.At(0); ev.Author != "user" || ev.Content.Role != genai.RoleUser {
				t.Errorf("saved event = {Author: %q, Role: %q}, want {Author: %q, Role: %q}", ev.Author, ev.Content.Role, "user", genai.RoleUser)
			}
			for _, err := range r.Run(t.Context(), userID, sessionID, genai.NewContentFromText("follow up", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("follow-up Run() error = %v", err)
				}
			}
			if len(m.reqs) != 1 {
				t.Fatalf("follow-up model requests = %d, want 1", len(m.reqs))
			}
			var roles []string
			for _, c := range m.reqs[0].Contents {
				for _, p := range c.Parts {
					if p.Text == "hello from live" {
						roles = append(roles, c.Role)
					}
				}
			}
			if !slices.Equal(roles, []string{genai.RoleUser}) {
				t.Errorf("follow-up model saw live message with roles %q, want [%q]", roles, genai.RoleUser)
			}
		})
	}
	t.Run("function response role preserved", func(t *testing.T) {
		raw := &genai.Content{Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{Name: "lookup"}}}}
		_, forwarded, _, svc := sendLive(t, agent.LiveRequest{Content: raw})
		if forwarded.Content.Role != "" {
			t.Errorf("forwarded function response Role = %q, want empty", forwarded.Content.Role)
		}
		if n := getRunLiveTestEvents(t, svc, sessionID).Len(); n != 0 {
			t.Errorf("saved events = %d, want 0", n)
		}
	})
	t.Run("nil content realtime input", func(t *testing.T) {
		_, forwarded, _, svc := sendLive(t, agent.LiveRequest{RealtimeInput: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{1}}})
		if forwarded.Content != nil || forwarded.RealtimeInput == nil {
			t.Errorf("forwarded request Content != nil or RealtimeInput == nil")
		}
		if n := getRunLiveTestEvents(t, svc, sessionID).Len(); n != 0 {
			t.Errorf("saved events = %d, want 0", n)
		}
	})
}
