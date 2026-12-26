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

package plugininternal

import (
	"errors"
	"iter"
	"slices"
	"strings"
	"testing"

	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

const pluginPanicValue = "plugin-boom"

func panicContexts(t *testing.T) (agent.InvocationContext, agent.Context) {
	t.Helper()
	a, err := agent.New(agent.Config{
		Name: "agent_1",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		InvocationID: "inv_1",
		Agent:        a,
	})
	return ictx, icontext.NewCallbackContext(ictx)
}

func managerWith(t *testing.T, cfgs ...plugin.Config) *PluginManager {
	t.Helper()
	var plugins []*plugin.Plugin
	for _, cfg := range cfgs {
		p, err := plugin.New(cfg)
		if err != nil {
			t.Fatalf("plugin.New(%q) error = %v", cfg.Name, err)
		}
		plugins = append(plugins, p)
	}
	pm, err := NewPluginManager(PluginConfig{Plugins: plugins})
	if err != nil {
		t.Fatalf("NewPluginManager() error = %v", err)
	}
	return pm
}

// A plugin is third-party code. The run-level callbacks have no recovery above
// them: a panic in one used to unwind whichever goroutine was draining
// Runner.Run, so the caller's `for ev, err := range` never saw an error and a
// host application had to wrap every run in a recover. Which of them survived
// depended on the root agent rather than on the callback -- under an llmagent
// the node scheduler turned the agent and model callbacks' panics into errors,
// and under any other root the same panic escaped -- so all eight are covered
// here and the behavior no longer varies by root. The three tool callbacks are
// left alone: recoverToolPanic already turns their panics into an error naming
// the tool.
// panicCallbackCase is one wrapped callback, configured to panic, with the way
// to invoke it.
type panicCallbackCase struct {
	name     string
	callback string
	cfg      func(*plugin.Config)
	run      func(*PluginManager, agent.InvocationContext, agent.Context) error
}

// panicCallbackCases covers every callback callPlugin wraps.
func panicCallbackCases() []panicCallbackCase {
	return []panicCallbackCase{
		{
			name:     "on user message",
			callback: "OnUserMessageCallback",
			cfg: func(c *plugin.Config) {
				c.OnUserMessageCallback = func(agent.InvocationContext, *genai.Content) (*genai.Content, error) {
					panic(pluginPanicValue)
				}
			},
			run: func(pm *PluginManager, ictx agent.InvocationContext, _ agent.Context) error {
				_, err := pm.RunOnUserMessageCallback(ictx, genai.NewContentFromText("hi", genai.RoleUser))
				return err
			},
		},
		{
			name:     "before run",
			callback: "BeforeRunCallback",
			cfg: func(c *plugin.Config) {
				c.BeforeRunCallback = func(agent.InvocationContext) (*genai.Content, error) {
					panic(pluginPanicValue)
				}
			},
			run: func(pm *PluginManager, ictx agent.InvocationContext, _ agent.Context) error {
				_, err := pm.RunBeforeRunCallback(ictx)
				return err
			},
		},
		{
			name:     "on event",
			callback: "OnEventCallback",
			cfg: func(c *plugin.Config) {
				c.OnEventCallback = func(agent.InvocationContext, *session.Event) (*session.Event, error) {
					panic(pluginPanicValue)
				}
			},
			run: func(pm *PluginManager, ictx agent.InvocationContext, _ agent.Context) error {
				_, err := pm.RunOnEventCallback(ictx, session.NewEvent(ictx, ictx.InvocationID()))
				return err
			},
		},
		{
			name:     "before agent",
			callback: "BeforeAgentCallback",
			cfg: func(c *plugin.Config) {
				c.BeforeAgentCallback = func(agent.Context) (*genai.Content, error) {
					panic(pluginPanicValue)
				}
			},
			run: func(pm *PluginManager, _ agent.InvocationContext, cctx agent.Context) error {
				_, err := pm.RunBeforeAgentCallback(cctx)
				return err
			},
		},
		{
			name:     "after agent",
			callback: "AfterAgentCallback",
			cfg: func(c *plugin.Config) {
				c.AfterAgentCallback = func(agent.Context) (*genai.Content, error) {
					panic(pluginPanicValue)
				}
			},
			run: func(pm *PluginManager, _ agent.InvocationContext, cctx agent.Context) error {
				_, err := pm.RunAfterAgentCallback(cctx)
				return err
			},
		},
		{
			name:     "before model",
			callback: "BeforeModelCallback",
			cfg: func(c *plugin.Config) {
				c.BeforeModelCallback = func(agent.Context, *model.LLMRequest) (*model.LLMResponse, error) {
					panic(pluginPanicValue)
				}
			},
			run: func(pm *PluginManager, _ agent.InvocationContext, cctx agent.Context) error {
				_, err := pm.RunBeforeModelCallback(cctx, &model.LLMRequest{})
				return err
			},
		},
		{
			name:     "after model",
			callback: "AfterModelCallback",
			cfg: func(c *plugin.Config) {
				c.AfterModelCallback = func(agent.Context, *model.LLMResponse, error) (*model.LLMResponse, error) {
					panic(pluginPanicValue)
				}
			},
			run: func(pm *PluginManager, _ agent.InvocationContext, cctx agent.Context) error {
				_, err := pm.RunAfterModelCallback(cctx, &model.LLMResponse{}, nil)
				return err
			},
		},
		{
			name:     "on model error",
			callback: "OnModelErrorCallback",
			cfg: func(c *plugin.Config) {
				c.OnModelErrorCallback = func(agent.Context, *model.LLMRequest, error) (*model.LLMResponse, error) {
					panic(pluginPanicValue)
				}
			},
			run: func(pm *PluginManager, _ agent.InvocationContext, cctx agent.Context) error {
				_, err := pm.RunOnModelErrorCallback(cctx, &model.LLMRequest{}, errors.New("model is down"))
				return err
			},
		},
	}
}

func TestPluginManager_CallbackPanicBecomesAnError(t *testing.T) {
	t.Parallel()

	tests := panicCallbackCases()

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cfg := plugin.Config{Name: "panicker"}
			tc.cfg(&cfg)
			pm := managerWith(t, cfg)
			ictx, cctx := panicContexts(t)

			var err error
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("the panic escaped the plugin manager: %v", r)
					}
				}()
				err = tc.run(pm, ictx, cctx)
			}()

			if err == nil {
				t.Fatalf("a panicking %s produced no error", tc.callback)
			}
			// The plugin and the callback are both named, because a deployment
			// with several plugins cannot otherwise tell which one failed.
			// adk-python's _run_callbacks carries both in its RuntimeError.
			for _, want := range []string{`plugin "panicker"`, tc.callback} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("the error does not mention %q:\n%v", want, err)
				}
			}
			// This error is what Runner.Run yields, and REST /run, SSE
			// /run_sse and the model all read it as its own text, so neither
			// the panic value nor the stack may travel in it. They go to the
			// span instead; TestPluginManager_CallbackPanicReachesTheSpan
			// covers that half.
			if leaked := leakedPanicDetail(err); leaked != "" {
				t.Errorf("the error carries %q, want it redacted:\n%v", leaked, err)
			}
			// The stack and the panic value must not reach the model. A
			// plugin runs for a sub-agent call too, so this error becomes a
			// function response whenever agenttool is in the picture, and
			// only a *PanicError is redacted there.
			text, panicked := toolinternal.ModelErrorText("sub", err)
			if !panicked {
				t.Errorf("ModelErrorText did not recognize the error as a recovered panic:\n%v", err)
			}
			if want := "Invoking `sub()` failed with an internal error."; text != want {
				t.Errorf("ModelErrorText() = %q, want %q", text, want)
			}
		})
	}
}

// AfterRunCallback has no way to report a failure, and every call site reaches
// it from a defer after the run's answer has shipped. A panic there is recorded
// on the span instead, and the plugins behind the one that panicked still run.
func TestPluginManager_AfterRunCallbackPanicIsIsolated(t *testing.T) {
	t.Parallel()

	laterRan := false
	pm := managerWith(t,
		plugin.Config{
			Name:             "panicker",
			AfterRunCallback: func(agent.InvocationContext) { panic(pluginPanicValue) },
		},
		plugin.Config{
			Name:             "later",
			AfterRunCallback: func(agent.InvocationContext) { laterRan = true },
		},
	)
	ictx, _ := panicContexts(t)

	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("the panic escaped RunAfterRunCallback: %v", r)
		}
	}()
	pm.RunAfterRunCallback(ictx)

	if !laterRan {
		t.Error("the plugin registered after the one that panicked did not run")
	}
}

// recordPanicOnSpan configures one plugin with cfg, runs call under a fresh
// invocation span with the given content-capture mode, and returns the
// exception messages recorded on that span together with its final status.
func recordPanicOnSpan(t *testing.T, capture string, cfg func(*plugin.Config), call func(*PluginManager, agent.InvocationContext, agent.Context)) ([]string, sdktrace.Status) {
	t.Helper()
	// t.Setenv makes a test using this non-parallel, which is what keeps the
	// capture mode it applies from reaching another test.
	spans := tracetest.NewInMemoryExporter()
	telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans)))
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", capture)
	telemetry.ApplyEnv()

	pluginCfg := plugin.Config{Name: "panicker"}
	cfg(&pluginCfg)
	pm := managerWith(t, pluginCfg)

	spanCtx, span := telemetry.StartTrace(t.Context(), "invocation")
	a, err := agent.New(agent.Config{
		Name: "agent_1",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	ictx := icontext.NewInvocationContext(spanCtx, icontext.InvocationContextParams{
		InvocationID: "inv_1",
		Agent:        a,
	})

	// Guarded so that a regression fails the test rather than crashing the
	// test binary before the others report.
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("the panic escaped the plugin manager: %v", r)
			}
		}()
		call(pm, ictx, icontext.NewCallbackContext(ictx))
	}()
	span.End()

	var recorded []string
	var status sdktrace.Status
	for _, s := range spans.GetSpans() {
		status = s.Status
		for _, ev := range s.Events {
			for _, attr := range ev.Attributes {
				if attr.Key == "exception.message" {
					recorded = append(recorded, attr.Value.AsString())
				}
			}
		}
	}
	return recorded, status
}

// leakedPanicDetail returns the first piece of a recovered panic that err
// still carries, or "" when err is redacted. The caller's error text is what
// reaches a client, so the panic value and either spelling of the stack are
// the three things it may never contain.
func leakedPanicDetail(err error) string {
	for _, leaked := range []string{pluginPanicValue, "\nstack: ", "goroutine "} {
		if strings.Contains(err.Error(), leaked) {
			return leaked
		}
	}
	return ""
}

func carries(recorded []string, want ...string) bool {
	return slices.ContainsFunc(recorded, func(msg string) bool {
		for _, w := range want {
			if !strings.Contains(msg, w) {
				return false
			}
		}
		return true
	})
}

// AfterRunCallback has no error return, so the span is the only place a panic
// in it can surface. Content capture is off by default, so the redacted
// message is recorded either way or an operator on the defaults sees nothing
// at all; the panic value itself is exception data and waits for capture.
func TestPluginManager_AfterRunCallbackPanicOnSpan(t *testing.T) {
	for _, tc := range []struct {
		name       string
		capture    string
		wantOnSpan bool
	}{
		{name: "content capture on spans", capture: "SPAN_ONLY", wantOnSpan: true},
		{name: "no content capture", capture: "", wantOnSpan: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			recorded, status := recordPanicOnSpan(t, tc.capture,
				func(c *plugin.Config) {
					c.AfterRunCallback = func(agent.InvocationContext) { panic(pluginPanicValue) }
				},
				func(pm *PluginManager, ictx agent.InvocationContext, _ agent.Context) {
					pm.RunAfterRunCallback(ictx)
				})

			if onSpan := carries(recorded, pluginPanicValue, "AfterRunCallback"); onSpan != tc.wantOnSpan {
				t.Errorf("the panic value is on the span = %v, want %v; recorded %q", onSpan, tc.wantOnSpan, recorded)
			}
			if !carries(recorded, `plugin "panicker" panicked in AfterRunCallback`) {
				t.Errorf("the redacted panic is not on the span; recorded %q", recorded)
			}
			// The exception event is the whole signal: the status stays Unset.
			// Going through telemetry.RecordError would fail the span, and
			// under agenttool that span is the enclosing execute_tool one
			// (StartInvocationSpan hands a nested runner a no-op span and an
			// unchanged context), so a tool that succeeded would be reported
			// as failed.
			if status.Code == codes.Error {
				t.Errorf("span status = %v, want it left alone: the run delivered its answer", status.Code)
			}
			if strings.Contains(status.Description, pluginPanicValue) {
				t.Errorf("the span status carries the panic value: %q", status.Description)
			}
		})
	}
}

// The error a callback panic returns is redacted, so the panic value and the
// stack have to reach the span instead or they are lost to an operator
// entirely. They are exception data, so they are recorded only when content
// capture is on, as telemetry.RecordPanic decides and as the workflow
// scheduler already does for a node panic. Every callback callPlugin wraps is
// covered, since they are handed an agent.InvocationContext or an
// agent.Context and the span is read off whichever one arrives.
func TestPluginManager_CallbackPanicReachesTheSpan(t *testing.T) {
	for _, cb := range panicCallbackCases() {
		for _, tc := range []struct {
			name       string
			capture    string
			wantOnSpan bool
		}{
			{name: "content capture on spans", capture: "SPAN_ONLY", wantOnSpan: true},
			{name: "no content capture", capture: "", wantOnSpan: false},
		} {
			t.Run(cb.name+"/"+tc.name, func(t *testing.T) {
				var runErr error
				recorded, _ := recordPanicOnSpan(t, tc.capture, cb.cfg,
					func(pm *PluginManager, ictx agent.InvocationContext, cctx agent.Context) {
						runErr = cb.run(pm, ictx, cctx)
					})

				if runErr == nil {
					t.Fatalf("a panicking %s produced no error", cb.callback)
				}
				if onSpan := carries(recorded, pluginPanicValue, cb.callback); onSpan != tc.wantOnSpan {
					t.Errorf("the panic value is on the span = %v, want %v; recorded %q", onSpan, tc.wantOnSpan, recorded)
				}
				// Capture mode decides what the span carries, never what the
				// caller is handed: runErr travels to a client as its own
				// text on every transport. Asserted in both modes because a
				// leak written into the SPAN_ONLY branch would otherwise pass
				// here and in the redaction test above, which runs on the
				// default capture setting alone.
				if leaked := leakedPanicDetail(runErr); leaked != "" {
					t.Errorf("the run error carries %q under capture %q, want it redacted:\n%v", leaked, tc.capture, runErr)
				}
				// Redaction must not have cost the error its attribution: a
				// deployment with several plugins reads these two names to
				// tell which one failed.
				for _, want := range []string{`plugin "panicker"`, cb.callback} {
					if !strings.Contains(runErr.Error(), want) {
						t.Errorf("the run error does not mention %q:\n%v", want, runErr)
					}
				}
			})
		}
	}
}
