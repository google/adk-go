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
	"google.golang.org/adk/v2/session/compaction"
)

// runErrorRecorder records a plugin's run lifecycle callbacks: how often
// AfterRunCallback ran and each OnRunErrorCallback error.
type runErrorRecorder struct {
	afterRuns   int
	agentErrors []error
	runErrors   []error
}

func (rec *runErrorRecorder) plugin(t *testing.T, cfg plugin.Config) *plugin.Plugin {
	t.Helper()
	if cfg.Name == "" {
		cfg.Name = "recorder"
	}
	cfg.AfterRunCallback = func(agent.InvocationContext) error {
		rec.afterRuns++
		return nil
	}
	cfg.OnAgentErrorCallback = func(_ agent.Context, _ agent.Agent, err error) error {
		rec.agentErrors = append(rec.agentErrors, err)
		return nil
	}
	cfg.OnRunErrorCallback = func(_ agent.InvocationContext, err error) {
		rec.runErrors = append(rec.runErrors, err)
	}
	p, err := plugin.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// checkAfterRun reports whether AfterRunCallback ran once for a run that did
// not fail (runErr nil) and not at all for one that did.
func (rec *runErrorRecorder) checkAfterRun(t *testing.T, runErr error) {
	t.Helper()
	want := 1
	if runErr != nil {
		want = 0
	}
	if rec.afterRuns != want {
		t.Errorf("AfterRunCallback calls = %d, want %d", rec.afterRuns, want)
	}
}

// checkRunErrors reports whether OnRunErrorCallback ran exactly once with an
// error wrapping every one of want, or not at all when want is empty.
func (rec *runErrorRecorder) checkRunErrors(t *testing.T, want ...error) {
	t.Helper()
	if len(want) == 0 {
		if len(rec.runErrors) != 0 {
			t.Errorf("OnRunErrorCallback calls = %v, want none", rec.runErrors)
		}
		return
	}
	if len(rec.runErrors) != 1 {
		t.Fatalf("OnRunErrorCallback calls = %d (%v), want 1", len(rec.runErrors), rec.runErrors)
	}
	for _, w := range want {
		if !errors.Is(rec.runErrors[0], w) {
			t.Errorf("OnRunErrorCallback error = %v, want it to wrap %v", rec.runErrors[0], w)
		}
	}
}

// notified returns the errors OnRunErrorCallback is expected to wrap: err, or
// none when err is nil.
func notified(err error) []error {
	if err == nil {
		return nil
	}
	return []error{err}
}

func TestRunner_RunLifecycleCallbacks(t *testing.T) {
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
		llmFailures bool // also run on the LlmAgent (node) path
	}{
		{name: "success", llmFailures: true},
		{name: "agent error", agentErrs: []error{agentErr}, wantRunErr: agentErr},
		{name: "first error is passed", agentErrs: []error{agentErr, secondErr}, wantRunErr: agentErr},
		{name: "before run error", beforeErr: beforeErr, wantRunErr: beforeErr, llmFailures: true},
		{name: "on event error", onEventErr: onEventErr, wantRunErr: onEventErr, llmFailures: true},
		{name: "user message error", userMsgErr: userMsgErr, wantRunErr: userMsgErr, llmFailures: true},
	}

	for _, kind := range []string{"custom", "llm"} {
		for _, tc := range tests {
			if kind == "llm" && !tc.llmFailures {
				continue
			}
			{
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
					p := rec.plugin(t, plugin.Config{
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
						PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{p}},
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
					if tc.wantRunErr == nil && len(gotErrs) != 0 {
						t.Errorf("Run errors = %v, want none", gotErrs)
					}
					if tc.wantRunErr != nil && (len(gotErrs) == 0 || !errors.Is(gotErrs[0], tc.wantRunErr)) {
						t.Errorf("Run errors = %v, want first %v", gotErrs, tc.wantRunErr)
					}

					rec.checkAfterRun(t, tc.wantRunErr)
					rec.checkRunErrors(t, notified(tc.wantRunErr)...)
				})
			}
		}
	}
}

func TestRunner_RunLifecycle_EarlyBreakIsNotAnError(t *testing.T) {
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
		PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{rec.plugin(t, plugin.Config{})}},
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
	rec.checkAfterRun(t, nil)
	rec.checkRunErrors(t)
}

func TestRunner_RunLifecycle_CallerCancellationIsNotAnError(t *testing.T) {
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
		PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{rec.plugin(t, plugin.Config{})}},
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
	rec.checkAfterRun(t, nil)
	rec.checkRunErrors(t)
}

func TestRunner_RunLive_ErrorCallbacks(t *testing.T) {
	agentErr := errors.New("live agent failed")
	startErr := errors.New("live agent could not start")
	beforeErr := errors.New("before run failed")
	onEventErr := errors.New("on event failed")
	afterRunErr := errors.New("after_run failed")

	tests := []struct {
		name          string
		afterRunErr   error // returned by a second plugin's AfterRunCallback
		startErr      error
		streamErr     error
		beforeErr     error
		onEventErr    error
		wantErr       error // what RunLive returns or yields first
		wantAgentErrs int
	}{
		{name: "success"},
		{name: "agent yields error", streamErr: agentErr, wantErr: agentErr, wantAgentErrs: 1},
		{name: "agent fails to start", startErr: startErr, wantErr: startErr, wantAgentErrs: 1},
		{name: "before run error", beforeErr: beforeErr, wantErr: beforeErr},
		// A runner-side failure is not the agent's: it reaches plugins only
		// through after_run.
		{name: "on event error", onEventErr: onEventErr, wantErr: onEventErr},
		// The stream has ended, so a failing after_run is not yielded but
		// still reaches on_run_error.
		{name: "after run error", afterRunErr: afterRunErr},
		// A failed run skips after_run, so its error cannot fail.
		{name: "agent error skips after run", streamErr: agentErr, afterRunErr: afterRunErr, wantErr: agentErr, wantAgentErrs: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			const appName, userID, sessionID = "testApp", "testUser", "testSession"
			sessionService := session.InMemoryService()
			if _, err := sessionService.Create(t.Context(), &session.CreateRequest{AppName: appName, UserID: userID, SessionID: sessionID}); err != nil {
				t.Fatal(err)
			}
			rec := &runErrorRecorder{}
			p := rec.plugin(t, plugin.Config{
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
				PluginConfig:   PluginConfig{Plugins: []*plugin.Plugin{p, failing}},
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
			if (tc.wantErr == nil) != (gotErr == nil) || !errors.Is(gotErr, tc.wantErr) {
				t.Errorf("RunLive error = %v, want %v", gotErr, tc.wantErr)
			}
			if len(rec.agentErrors) != tc.wantAgentErrs {
				t.Errorf("OnAgentErrorCallback calls = %d (%v), want %d", len(rec.agentErrors), rec.agentErrors, tc.wantAgentErrs)
			}
			rec.checkAfterRun(t, tc.wantErr)
			if tc.wantErr != nil {
				rec.checkRunErrors(t, tc.wantErr)
				if len(rec.runErrors) == 1 && errors.Is(rec.runErrors[0], afterRunErr) {
					t.Errorf("OnRunErrorCallback error = %v, want no after_run error on a failed run", rec.runErrors[0])
				}
			} else {
				rec.checkRunErrors(t, notified(tc.afterRunErr)...)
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
	})
	if err != nil {
		t.Fatal(err)
	}
	rec := &runErrorRecorder{}
	r, err := New(Config{
		AppName: "test", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true,
		PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{failing, rec.plugin(t, plugin.Config{Name: "observer"})}},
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
	if len(rec.agentErrors) != 1 || !errors.Is(rec.agentErrors[0], agentErr) {
		t.Errorf("observer OnAgentErrorCallback errors = %v, want [%v]", rec.agentErrors, agentErr)
	}
	rec.checkRunErrors(t, agentErr)
}

func TestRunner_AfterRunCallbackError(t *testing.T) {
	firstErr := errors.New("first after_run failed")
	secondErr := errors.New("second after_run failed")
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
			failing := func(name string, err error) *plugin.Plugin {
				p, perr := plugin.New(plugin.Config{
					Name:             name,
					AfterRunCallback: func(agent.InvocationContext) error { return err },
				})
				if perr != nil {
					t.Fatal(perr)
				}
				return p
			}
			rec := &runErrorRecorder{}
			plugins := []*plugin.Plugin{failing("first", firstErr), rec.plugin(t, plugin.Config{}), failing("second", secondErr)}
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
			if len(gotErrs) != 1 || !errors.Is(gotErrs[0], firstErr) || !errors.Is(gotErrs[0], secondErr) {
				t.Fatalf("Run errors = %v, want one joining %v and %v", gotErrs, firstErr, secondErr)
			}
			// Every plugin's after_run ran, with no run error: the failure is
			// in after_run itself.
			rec.checkAfterRun(t, nil)
			rec.checkRunErrors(t, firstErr, secondErr)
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
		PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{failing, rec.plugin(t, plugin.Config{})}},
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
	// The error cannot be yielded after the caller stopped, but it still
	// reaches on_run_error.
	rec.checkRunErrors(t, afterRunErr)
}

// A post-invocation compaction failure is a run error after_run cannot see: it
// is reported to on_run_error once every after_run has run, on the drained
// path (where the caller also receives it) and on an early exit (where it is
// only logged). The agent path and the LlmAgent (node) path both report it.
func TestRunner_CompactionFailureNotifiesOnRunError(t *testing.T) {
	for _, kind := range []string{"custom", "llm"} {
		for _, stop := range []bool{false, true} {
			name := kind + "/drained"
			if stop {
				name = kind + "/early break"
			}
			t.Run(name, func(t *testing.T) {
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
								ev.Content = genai.NewContentFromText("reply", genai.RoleModel)
								yield(ev, nil)
							}
						},
					}))
				}
				rec := &runErrorRecorder{}
				r, err := New(Config{
					AppName: "test", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true,
					Compaction:   &compaction.Config{CompactionInterval: 1, Summarizer: failingSummarizer{}},
					PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{rec.plugin(t, plugin.Config{})}},
				})
				if err != nil {
					t.Fatal(err)
				}
				var gotErr error
				for _, err := range r.Run(t.Context(), "user", "session", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
					if err != nil {
						gotErr = err
					}
					if stop {
						break
					}
				}
				if !stop && !errors.Is(gotErr, compaction.ErrCompaction) {
					t.Errorf("Run error = %v, want an ErrCompaction", gotErr)
				}
				rec.checkAfterRun(t, nil)
				rec.checkRunErrors(t, compaction.ErrCompaction)
			})
		}
	}
}
