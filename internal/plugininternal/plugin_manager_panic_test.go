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
// host application had to wrap every run in a recover. The tool callbacks
// reach their caller through recoverToolPanic and the model callbacks through
// the node scheduler, so those already end as errors and are left alone.
func TestPluginManager_CallbackPanicBecomesAnError(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		callback string
		cfg      func(*plugin.Config)
		run      func(*PluginManager, agent.InvocationContext, agent.Context) error
	}{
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
			for _, leaked := range []string{pluginPanicValue, "\nstack: ", "goroutine "} {
				if strings.Contains(err.Error(), leaked) {
					t.Errorf("the error carries %q, want it redacted:\n%v", leaked, err)
				}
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

// recordPanicOnSpan runs call under a fresh invocation span with the given
// content-capture mode and returns the exception messages recorded on that
// span, together with its final status.
func recordPanicOnSpan(t *testing.T, capture string, call func(*PluginManager, agent.InvocationContext)) ([]string, sdktrace.Status) {
	t.Helper()
	// t.Setenv makes a test using this non-parallel, which is what keeps the
	// capture mode it applies from reaching another test.
	spans := tracetest.NewInMemoryExporter()
	telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans)))
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", capture)
	telemetry.ApplyEnv()

	pm := managerWith(t, plugin.Config{
		Name:             "panicker",
		AfterRunCallback: func(agent.InvocationContext) { panic(pluginPanicValue) },
		BeforeRunCallback: func(agent.InvocationContext) (*genai.Content, error) {
			panic(pluginPanicValue)
		},
		BeforeAgentCallback: func(agent.Context) (*genai.Content, error) {
			panic(pluginPanicValue)
		},
	})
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
		call(pm, ictx)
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
			recorded, status := recordPanicOnSpan(t, tc.capture, func(pm *PluginManager, ictx agent.InvocationContext) {
				pm.RunAfterRunCallback(ictx)
			})

			if onSpan := carries(recorded, pluginPanicValue, "AfterRunCallback"); onSpan != tc.wantOnSpan {
				t.Errorf("the panic value is on the span = %v, want %v; recorded %q", onSpan, tc.wantOnSpan, recorded)
			}
			if !carries(recorded, `plugin "panicker" panicked in AfterRunCallback`) {
				t.Errorf("the redacted panic is not on the span; recorded %q", recorded)
			}
			// Recording it through telemetry.RecordError also fails the span.
			// The run itself succeeded, so this is the one signal that
			// something went wrong after the answer shipped; a trace-based
			// alert sees it.
			if status.Code != codes.Error {
				t.Errorf("span status = %v, want %v (the panic must fail the span)", status.Code, codes.Error)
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
// scheduler already does for a node panic.
func TestPluginManager_CallbackPanicReachesTheSpan(t *testing.T) {
	// The wrapped callbacks are handed either an agent.InvocationContext or an
	// agent.Context, and the span is read off whichever one arrives, so both
	// forms are exercised.
	for _, cb := range []struct {
		name string
		call func(*PluginManager, agent.InvocationContext) error
	}{
		{
			name: "BeforeRunCallback",
			call: func(pm *PluginManager, ictx agent.InvocationContext) error {
				_, err := pm.RunBeforeRunCallback(ictx)
				return err
			},
		},
		{
			name: "BeforeAgentCallback",
			call: func(pm *PluginManager, ictx agent.InvocationContext) error {
				_, err := pm.RunBeforeAgentCallback(icontext.NewCallbackContext(ictx))
				return err
			},
		},
	} {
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
				recorded, _ := recordPanicOnSpan(t, tc.capture, func(pm *PluginManager, ictx agent.InvocationContext) {
					runErr = cb.call(pm, ictx)
				})

				if runErr == nil {
					t.Fatalf("a panicking %s produced no error", cb.name)
				}
				if onSpan := carries(recorded, pluginPanicValue, cb.name); onSpan != tc.wantOnSpan {
					t.Errorf("the panic value is on the span = %v, want %v; recorded %q", onSpan, tc.wantOnSpan, recorded)
				}
			})
		}
	}
}
