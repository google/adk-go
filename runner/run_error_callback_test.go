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
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

// runErrorRecorder counts the run lifecycle callbacks of two plugins: one that
// registers OnRunErrorCallback (opted in) and a legacy one that does not.
type runErrorRecorder struct {
	optInAfterRun  int
	legacyAfterRun int
	agentErrors    []error
	runErrors      []error
}

func (rec *runErrorRecorder) plugins(t *testing.T, cfg plugin.Config) []*plugin.Plugin {
	t.Helper()
	cfg.Name = "opt_in"
	cfg.AfterRunCallback = func(agent.InvocationContext) error { rec.optInAfterRun++; return nil }
	cfg.OnAgentErrorCallback = func(_ agent.Context, _ agent.Agent, err error) error {
		rec.agentErrors = append(rec.agentErrors, err)
		return nil
	}
	cfg.OnRunErrorCallback = func(_ agent.InvocationContext, err error) error {
		rec.runErrors = append(rec.runErrors, err)
		return nil
	}
	optIn, err := plugin.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	legacy, err := plugin.New(plugin.Config{
		Name:             "legacy",
		AfterRunCallback: func(agent.InvocationContext) error { rec.legacyAfterRun++; return nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	return []*plugin.Plugin{optIn, legacy}
}

func TestRunner_OnRunErrorCallback(t *testing.T) {
	agentErr := errors.New("agent failed")
	secondErr := errors.New("second failure")
	beforeErr := errors.New("before run failed")
	userMsgErr := errors.New("user message rejected")
	onEventErr := errors.New("on event failed")

	tests := []struct {
		name string
		// agentErrs are yielded by a custom agent, in order, after one event.
		agentErrs   []error
		beforeErr   error
		userMsgErr  error
		onEventErr  error
		wantRunErr  error
		wantOptIn   int
		wantLegacy  int
		llmFailures bool // also run on the LlmAgent (node) path
	}{
		{name: "success", wantOptIn: 1, wantLegacy: 1, llmFailures: true},
		{name: "agent error", agentErrs: []error{agentErr}, wantRunErr: agentErr, wantLegacy: 1},
		{name: "only the first error is reported", agentErrs: []error{agentErr, secondErr}, wantRunErr: agentErr, wantLegacy: 1},
		{name: "before run error", beforeErr: beforeErr, wantRunErr: beforeErr, wantLegacy: 1, llmFailures: true},
		{name: "on event error", onEventErr: onEventErr, wantRunErr: onEventErr, wantLegacy: 1, llmFailures: true},
		// on_user_message fails before after_run is registered, so neither
		// plugin's after_run runs, as before this callback existed.
		{name: "user message error", userMsgErr: userMsgErr, wantRunErr: userMsgErr, llmFailures: true},
	}

	for _, kind := range []string{"custom", "llm"} {
		for _, tc := range tests {
			if kind == "llm" && !tc.llmFailures {
				continue
			}
			t.Run(kind+"/"+tc.name, func(t *testing.T) {
				var a agent.Agent
				var err error
				if kind == "llm" {
					a, err = llmagent.New(llmagent.Config{Name: "assistant", Model: &scriptedModel{replyFmt: "reply %d"}})
				} else {
					a, err = agent.New(agent.Config{
						Name: "assistant",
						Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
							return func(yield func(*session.Event, error) bool) {
								ev := session.NewEvent(ctx, ctx.InvocationID())
								ev.Author = "assistant"
								ev.Content = genai.NewContentFromText("hi", genai.RoleModel)
								if !yield(ev, nil) {
									return
								}
								for _, e := range tc.agentErrs {
									if !yield(nil, e) {
										return
									}
								}
							}
						},
					})
				}
				if err != nil {
					t.Fatal(err)
				}

				rec := &runErrorRecorder{}
				plugins := rec.plugins(t, plugin.Config{
					OnUserMessageCallback: func(agent.InvocationContext, *genai.Content) (*genai.Content, error) {
						return nil, tc.userMsgErr
					},
					BeforeRunCallback: func(agent.InvocationContext) (*genai.Content, error) {
						return nil, tc.beforeErr
					},
					OnEventCallback: func(agent.InvocationContext, *session.Event) (*session.Event, error) {
						return nil, tc.onEventErr
					},
				})
				r, err := New(Config{
					AppName: "test", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true,
					PluginConfig: PluginConfig{Plugins: plugins},
				})
				if err != nil {
					t.Fatal(err)
				}

				var firstErr error
				for _, err := range r.Run(t.Context(), "user", "session", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
					if err != nil && firstErr == nil {
						firstErr = err
					}
				}
				if !errors.Is(firstErr, tc.wantRunErr) {
					t.Errorf("Run first error = %v, want %v", firstErr, tc.wantRunErr)
				}

				wantRunErrors := 0
				if tc.wantRunErr != nil {
					wantRunErrors = 1
				}
				if len(rec.runErrors) != wantRunErrors {
					t.Fatalf("OnRunErrorCallback calls = %d (%v), want %d", len(rec.runErrors), rec.runErrors, wantRunErrors)
				}
				if wantRunErrors == 1 && !errors.Is(rec.runErrors[0], tc.wantRunErr) {
					t.Errorf("OnRunErrorCallback error = %v, want %v", rec.runErrors[0], tc.wantRunErr)
				}
				if rec.optInAfterRun != tc.wantOptIn || rec.legacyAfterRun != tc.wantLegacy {
					t.Errorf("AfterRun calls opt-in/legacy = %d/%d, want %d/%d", rec.optInAfterRun, rec.legacyAfterRun, tc.wantOptIn, tc.wantLegacy)
				}
			})
		}
	}
}

func TestRunner_OnRunErrorCallback_EarlyBreakIsNotAnError(t *testing.T) {
	a := must(agent.New(agent.Config{
		Name: "assistant",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				for range 3 {
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "assistant"
					if !yield(ev, nil) {
						return
					}
				}
			}
		},
	}))
	rec := &runErrorRecorder{}
	r, err := New(Config{
		AppName: "test", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true,
		PluginConfig: PluginConfig{Plugins: rec.plugins(t, plugin.Config{})},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range r.Run(t.Context(), "user", "session", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
		break
	}
	if len(rec.runErrors) != 0 || rec.optInAfterRun != 1 || rec.legacyAfterRun != 1 {
		t.Errorf("run errors/opt-in after_run/legacy after_run = %d/%d/%d, want 0/1/1", len(rec.runErrors), rec.optInAfterRun, rec.legacyAfterRun)
	}
}

func TestRunner_OnRunErrorCallback_CallerCancellationIsNotAnError(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	a := must(agent.New(agent.Config{
		Name: "assistant",
		Run: func(ictx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				cancel()
				yield(nil, ictx.Err())
			}
		},
	}))
	rec := &runErrorRecorder{}
	r, err := New(Config{
		AppName: "test", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true,
		PluginConfig: PluginConfig{Plugins: rec.plugins(t, plugin.Config{})},
	})
	if err != nil {
		t.Fatal(err)
	}
	var gotErr error
	for _, err := range r.Run(ctx, "user", "session", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			gotErr = err
		}
	}
	if !errors.Is(gotErr, context.Canceled) {
		t.Fatalf("Run error = %v, want context.Canceled", gotErr)
	}
	if len(rec.runErrors) != 0 {
		t.Errorf("OnRunErrorCallback called for caller cancellation: %v", rec.runErrors)
	}
	if rec.optInAfterRun != 1 || rec.legacyAfterRun != 1 {
		t.Errorf("AfterRun calls opt-in/legacy = %d/%d, want 1/1", rec.optInAfterRun, rec.legacyAfterRun)
	}
}

func TestRunner_RunLive_ErrorCallbacks(t *testing.T) {
	agentErr := errors.New("live agent failed")
	startErr := errors.New("live agent could not start")
	beforeErr := errors.New("before run failed")
	onEventErr := errors.New("on event failed")
	afterRunErr := errors.New("after_run failed")

	tests := []struct {
		name          string
		afterRunErr   error
		startErr      error
		streamErr     error
		beforeErr     error
		onEventErr    error
		wantErr       error
		wantRunErr    error // defaults to wantErr
		wantAgentErrs int
		wantOptIn     int
		wantLegacy    int
	}{
		{name: "success", wantOptIn: 1, wantLegacy: 1},
		{name: "agent yields error", streamErr: agentErr, wantErr: agentErr, wantAgentErrs: 1, wantLegacy: 1},
		{name: "agent fails to start", startErr: startErr, wantErr: startErr, wantAgentErrs: 1, wantLegacy: 1},
		{name: "before run error", beforeErr: beforeErr, wantErr: beforeErr, wantLegacy: 1},
		// A runner-side failure is not the agent's: on_run_error only.
		{name: "on event error", onEventErr: onEventErr, wantErr: onEventErr, wantLegacy: 1},
		// The stream has ended, so a failing after_run is not yielded but
		// still reaches on_run_error.
		{name: "after run error", afterRunErr: afterRunErr, wantRunErr: afterRunErr, wantOptIn: 1, wantLegacy: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			const appName, userID, sessionID = "testApp", "testUser", "testSession"
			sessionService := session.InMemoryService()
			if _, err := sessionService.Create(t.Context(), &session.CreateRequest{AppName: appName, UserID: userID, SessionID: sessionID}); err != nil {
				t.Fatal(err)
			}
			rec := &runErrorRecorder{}
			plugins := rec.plugins(t, plugin.Config{
				BeforeRunCallback: func(agent.InvocationContext) (*genai.Content, error) {
					return nil, tc.beforeErr
				},
				OnEventCallback: func(agent.InvocationContext, *session.Event) (*session.Event, error) {
					return nil, tc.onEventErr
				},
			})
			failing, err := plugin.New(plugin.Config{
				Name:             "failing_after_run",
				AfterRunCallback: func(agent.InvocationContext) error { return tc.afterRunErr },
			})
			if err != nil {
				t.Fatal(err)
			}
			plugins = append(plugins, failing)
			r, err := New(Config{
				AppName: appName,
				Agent: &mockLiveAgent{
					Agent: must(agent.New(agent.Config{Name: "test_agent"})),
					runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
						if tc.startErr != nil {
							return nil, nil, tc.startErr
						}
						return &dummyLiveSession{}, func(yield func(*session.Event, error) bool) {
							if !yield(session.NewEvent(ctx, ctx.InvocationID()), nil) {
								return
							}
							if tc.streamErr != nil {
								yield(nil, tc.streamErr)
							}
						}, nil
					},
				},
				SessionService: sessionService,
				PluginConfig:   PluginConfig{Plugins: plugins},
			})
			if err != nil {
				t.Fatal(err)
			}

			var gotErr error
			_, events, err := r.RunLive(t.Context(), userID, sessionID, agent.LiveRunConfig{})
			if err != nil {
				gotErr = err
			} else {
				for _, err := range events {
					if err != nil && gotErr == nil {
						gotErr = err
					}
				}
			}
			if !errors.Is(gotErr, tc.wantErr) {
				t.Errorf("RunLive error = %v, want %v", gotErr, tc.wantErr)
			}
			if len(rec.agentErrors) != tc.wantAgentErrs {
				t.Errorf("OnAgentErrorCallback calls = %d (%v), want %d", len(rec.agentErrors), rec.agentErrors, tc.wantAgentErrs)
			}
			wantRunErr := tc.wantRunErr
			if wantRunErr == nil {
				wantRunErr = tc.wantErr
			}
			wantRunErrors := 0
			if wantRunErr != nil {
				wantRunErrors = 1
			}
			if len(rec.runErrors) != wantRunErrors {
				t.Fatalf("OnRunErrorCallback calls = %d (%v), want %d", len(rec.runErrors), rec.runErrors, wantRunErrors)
			}
			if wantRunErrors == 1 && !errors.Is(rec.runErrors[0], wantRunErr) {
				t.Errorf("OnRunErrorCallback error = %v, want %v", rec.runErrors[0], wantRunErr)
			}
			if rec.optInAfterRun != tc.wantOptIn || rec.legacyAfterRun != tc.wantLegacy {
				t.Errorf("AfterRun calls opt-in/legacy = %d/%d, want %d/%d", rec.optInAfterRun, rec.legacyAfterRun, tc.wantOptIn, tc.wantLegacy)
			}
		})
	}
}

func TestRunner_ErrorCallbackFailureDoesNotStopOthers(t *testing.T) {
	agentErr := errors.New("agent failed")
	a := must(agent.New(agent.Config{
		Name: "assistant",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				yield(nil, agentErr)
			}
		},
	}))
	failing, err := plugin.New(plugin.Config{
		Name: "failing",
		OnAgentErrorCallback: func(agent.Context, agent.Agent, error) error {
			return errors.New("on_agent_error failed")
		},
		OnRunErrorCallback: func(agent.InvocationContext, error) error {
			return errors.New("on_run_error failed")
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var agentErrs, runErrs []error
	observer, err := plugin.New(plugin.Config{
		Name: "observer",
		OnAgentErrorCallback: func(_ agent.Context, _ agent.Agent, err error) error {
			agentErrs = append(agentErrs, err)
			return nil
		},
		OnRunErrorCallback: func(_ agent.InvocationContext, err error) error {
			runErrs = append(runErrs, err)
			return nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := New(Config{
		AppName: "test", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true,
		PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{failing, observer}},
	})
	if err != nil {
		t.Fatal(err)
	}
	var gotErrs []error
	for _, err := range r.Run(t.Context(), "user", "session", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			gotErrs = append(gotErrs, err)
		}
	}
	if len(gotErrs) != 1 || !errors.Is(gotErrs[0], agentErr) {
		t.Errorf("Run errors = %v, want only %v", gotErrs, agentErr)
	}
	if len(agentErrs) != 1 || !errors.Is(agentErrs[0], agentErr) {
		t.Errorf("observer OnAgentErrorCallback errors = %v, want [%v]", agentErrs, agentErr)
	}
	if len(runErrs) != 1 || !errors.Is(runErrs[0], agentErr) {
		t.Errorf("observer OnRunErrorCallback errors = %v, want [%v]", runErrs, agentErr)
	}
}

func TestRunner_AfterRunCallbackError(t *testing.T) {
	afterRunErr := errors.New("after_run failed")
	for _, kind := range []string{"custom", "llm"} {
		t.Run(kind, func(t *testing.T) {
			var a agent.Agent
			if kind == "llm" {
				a = must(llmagent.New(llmagent.Config{Name: "assistant", Model: &scriptedModel{replyFmt: "reply %d"}}))
			} else {
				a = must(agent.New(agent.Config{
					Name: "assistant",
					Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {
							ev := session.NewEvent(ctx, ctx.InvocationID())
							ev.Author = "assistant"
							ev.Content = genai.NewContentFromText("ok", genai.RoleModel)
							yield(ev, nil)
						}
					},
				}))
			}
			var failingRunErrs []error
			failing, err := plugin.New(plugin.Config{
				Name:             "failing",
				AfterRunCallback: func(agent.InvocationContext) error { return afterRunErr },
				OnRunErrorCallback: func(_ agent.InvocationContext, err error) error {
					failingRunErrs = append(failingRunErrs, err)
					return nil
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			rec := &runErrorRecorder{}
			plugins := append([]*plugin.Plugin{failing}, rec.plugins(t, plugin.Config{})...)
			r, err := New(Config{
				AppName: "test", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true,
				PluginConfig: PluginConfig{Plugins: plugins},
			})
			if err != nil {
				t.Fatal(err)
			}
			var gotErrs []error
			for _, err := range r.Run(t.Context(), "user", "session", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					gotErrs = append(gotErrs, err)
				}
			}
			if len(gotErrs) != 1 || !errors.Is(gotErrs[0], afterRunErr) {
				t.Fatalf("Run errors = %v, want one wrapping %v", gotErrs, afterRunErr)
			}
			// The later plugins' after_run still ran: the failure is in
			// after_run itself, not an earlier run error.
			if rec.optInAfterRun != 1 || rec.legacyAfterRun != 1 {
				t.Errorf("AfterRun calls opt-in/legacy = %d/%d, want 1/1", rec.optInAfterRun, rec.legacyAfterRun)
			}
			if len(rec.runErrors) != 1 || !errors.Is(rec.runErrors[0], afterRunErr) {
				t.Errorf("observer OnRunErrorCallback errors = %v, want one wrapping %v", rec.runErrors, afterRunErr)
			}
			if len(failingRunErrs) != 1 || !errors.Is(failingRunErrs[0], afterRunErr) {
				t.Errorf("failing plugin OnRunErrorCallback errors = %v, want one wrapping %v", failingRunErrs, afterRunErr)
			}
		})
	}
}

func TestRunner_AfterRunCallbackError_EarlyBreak(t *testing.T) {
	afterRunErr := errors.New("after_run failed")
	a := must(agent.New(agent.Config{
		Name: "assistant",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				for range 2 {
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Author = "assistant"
					if !yield(ev, nil) {
						return
					}
				}
			}
		},
	}))
	failing, err := plugin.New(plugin.Config{
		Name:             "failing",
		AfterRunCallback: func(agent.InvocationContext) error { return afterRunErr },
	})
	if err != nil {
		t.Fatal(err)
	}
	rec := &runErrorRecorder{}
	r, err := New(Config{
		AppName: "test", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true,
		PluginConfig: PluginConfig{Plugins: append([]*plugin.Plugin{failing}, rec.plugins(t, plugin.Config{})...)},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range r.Run(t.Context(), "user", "session", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
		break
	}
	// The error cannot be yielded after the caller stopped, but it is still
	// a run error.
	if len(rec.runErrors) != 1 || !errors.Is(rec.runErrors[0], afterRunErr) {
		t.Errorf("OnRunErrorCallback errors = %v, want one wrapping %v", rec.runErrors, afterRunErr)
	}
}
