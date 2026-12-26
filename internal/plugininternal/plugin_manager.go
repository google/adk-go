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
	"context"
	"errors"
	"fmt"
	"runtime/debug"
	"slices"
	"time"

	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/plugininternal/plugincontext"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// BeforeRunReplyKey identifies persisted replies that bypassed agent execution.
const BeforeRunReplyKey = "adk:before_run_reply"

// defaultCloseTimeout bounds each plugin's Close call when CloseTimeout <= 0.
// Set to 30s so plugins with multi-step shutdown drains (such as
// agentanalytics, which can take ~2.5 * its 10s default ShutdownTimeout) are
// not cut short by default. A var so tests can shorten it instead of waiting
// thirty seconds.
var defaultCloseTimeout = 30 * time.Second

type PluginConfig struct {
	Plugins      []*plugin.Plugin
	CloseTimeout time.Duration
}

// PluginManager manages the registration and execution of plugins.
type PluginManager struct {
	plugins      []*plugin.Plugin
	closeTimeout time.Duration
}

// NewPluginManager creates a new PluginManager.
func NewPluginManager(cfg PluginConfig) (*PluginManager, error) {
	pm := &PluginManager{
		closeTimeout: cfg.CloseTimeout,
		plugins:      make([]*plugin.Plugin, 0, len(cfg.Plugins)),
	}

	// Register plugins defined in the config
	for _, p := range cfg.Plugins {
		err := pm.registerPlugin(p)
		if err != nil {
			return nil, err
		}
	}

	return pm, nil
}

// RegisterPlugin adds a new plugin to the manager.
func (pm *PluginManager) registerPlugin(plugin *plugin.Plugin) error {
	if plugin == nil {
		return fmt.Errorf("cannot register nil plugin")
	}
	for _, p := range pm.plugins {
		if p.Name() == plugin.Name() {
			return fmt.Errorf("plugin with name '%s' already registered", plugin.Name())
		}
	}
	pm.plugins = append(pm.plugins, plugin)
	return nil
}

// HasPlugins reports whether the PluginManager has any registered plugins.
// It is safe to call on a nil PluginManager.
func (pm *PluginManager) HasPlugins() bool {
	if pm == nil {
		return false
	}
	return len(pm.plugins) > 0
}

// Plugins returns a shallow copy of the registered plugins in registration
// order, or nil if no plugins are registered. It is safe to call on a nil
// PluginManager.
func (pm *PluginManager) Plugins() []*plugin.Plugin {
	if pm == nil || len(pm.plugins) == 0 {
		return nil
	}
	return slices.Clone(pm.plugins)
}

// callPlugin runs one plugin callback, turning a panic into an error that names
// the plugin and the callback. A plugin is third-party code, and a panic in one
// otherwise unwinds whichever goroutine is draining Runner.Run: the caller
// reads `for ev, err := range r.Run(...)`, so the loop body never runs and err
// is never set. adk-python likewise lets no plugin exception escape as itself,
// re-raising it as a RuntimeError that carries both names (_run_callbacks in
// plugins/plugin_manager.py).
//
// Recovery used to depend on the root agent rather than on the callback. An
// llmagent root reaches its agent through the workflow scheduler, which turns a
// panic into an error, so BeforeAgent and the model callbacks already failed
// cleanly there; under a sequentialagent, parallelagent, loopagent or plain
// agent.New root, Runner calls Run directly and the same panic escaped. Doing
// it here covers every root.
//
// The error that comes back is redacted: it names the plugin and the callback
// and nothing else. A run error reaches REST /run and SSE /run_sse clients and
// the model verbatim, so the panic value and the goroutine stack go to the
// span instead, through telemetry.RecordPanic, which writes them only when
// content capture is on. This is the rule workflow/scheduler.go already keeps
// for a node panic; a plugin callback under an llmagent root reaches its agent
// through that scheduler, so returning the full error here would undo it.
//
// This is a deliberate divergence from adk-python, whose _run_callbacks
// interpolates the exception into the RuntimeError it raises and does not
// redact: Go's run error has readers Python's does not.
//
// It is still a *PanicError, which Redacted preserves, so that ModelErrorText
// recognizes it wherever it becomes a function response: agenttool starts its
// sub-runner with the parent's plugins, so a callback that panics for a
// sub-agent arrives in the parent's flow as that call's error.
//
// The tool callbacks are left alone: recoverToolPanic already turns their
// panics into a *PanicError naming the tool, and the flow and
// plugin/retryandreflect read that one.
func callPlugin[T any](ctx context.Context, pluginName, callback string, step func() (T, error)) (result T, err error) {
	defer func() {
		if r := recover(); r != nil {
			fullErr := toolinternal.NewPluginPanicError(pluginName, callback, r, debug.Stack())
			telemetry.RecordPanic(trace.SpanFromContext(ctx), fullErr)
			err = fullErr.Redacted()
		}
	}()
	return step()
}

// RunOnUserMessageCallback runs the OnUserMessageCallback for all plugins.
func (pm *PluginManager) RunOnUserMessageCallback(cctx agent.InvocationContext, userMessage *genai.Content) (*genai.Content, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.OnUserMessageCallback()
		if callback != nil {
			newContent, err := callPlugin(cctx, plugin.Name(), "OnUserMessageCallback", func() (*genai.Content, error) {
				return callback(cctx, userMessage)
			})
			if err != nil {
				return nil, err
			}
			if newContent != nil {
				return newContent, nil // Early exit
			}
		}
	}
	return nil, nil
}

// RunBeforeRunCallback runs the BeforeRunCallback for all plugins.
func (pm *PluginManager) RunBeforeRunCallback(cctx agent.InvocationContext) (*genai.Content, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.BeforeRunCallback()
		if callback != nil {
			newContent, err := callPlugin(cctx, plugin.Name(), "BeforeRunCallback", func() (*genai.Content, error) {
				return callback(cctx)
			})
			if err != nil {
				return nil, err
			}
			if newContent != nil {
				return newContent, nil // Early exit
			}
		}
	}
	return nil, nil
}

// RunAfterRunCallback runs the AfterRunCallback for all plugins. It returns
// nothing, so there is no channel to report a failure on; a panic is recorded
// on the span instead and the remaining plugins still run, as for
// OnAgentErrorCallback.
//
// This diverges from adk-python, which runs after_run_callback through
// _run_callbacks: there a plugin exception becomes a RuntimeError that fails
// the run and stops the plugins behind it. Go cannot do the first half without
// giving this method an error return that none of its four call sites, all
// defers, could act on, and suppressing the failure while still skipping the
// later plugins would lose the notification for no gain.
//
// The redacted error is recorded on the span unconditionally, so that a panic
// here is visible to an operator running with content capture off, which is
// the default; the panic value and the stack go through telemetry.RecordPanic,
// which writes them only when capture is on.
//
// It goes on as a bare exception event rather than through
// telemetry.RecordError, which would also set the span's status. The span here
// is not always this run's: a nested runner gets a no-op span from
// StartInvocationSpan and an unchanged context, so under agenttool
// trace.SpanFromContext resolves to the enclosing execute_tool span, and
// failing it would report a tool that succeeded as failed. The run that owns
// this callback has already delivered its answer either way.
func (pm *PluginManager) RunAfterRunCallback(cctx agent.InvocationContext) {
	for _, plugin := range pm.plugins {
		callback := plugin.AfterRunCallback()
		if callback == nil {
			continue
		}
		func() {
			defer func() {
				if r := recover(); r != nil {
					fullErr := toolinternal.NewPluginPanicError(plugin.Name(), "AfterRunCallback", r, debug.Stack())
					span := trace.SpanFromContext(cctx)
					span.RecordError(fullErr.Redacted())
					telemetry.RecordPanic(span, fullErr)
				}
			}()
			callback(cctx)
		}()
	}
}

// RunOnEventCallback runs the OnEventCallback for all plugins.
func (pm *PluginManager) RunOnEventCallback(cctx agent.InvocationContext, event *session.Event) (*session.Event, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.OnEventCallback()
		if callback != nil {
			newEvent, err := callPlugin(cctx, plugin.Name(), "OnEventCallback", func() (*session.Event, error) {
				return callback(cctx, event)
			})
			if err != nil {
				return nil, err
			}
			if newEvent != nil {
				return newEvent, nil // Early exit
			}
		}
	}
	return nil, nil
}

// RunBeforeAgentCallback runs the BeforeAgentCallback for all plugins.
func (pm *PluginManager) RunBeforeAgentCallback(cctx agent.Context) (*genai.Content, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.BeforeAgentCallback()
		if callback != nil {
			newContent, err := callPlugin(cctx, plugin.Name(), "BeforeAgentCallback", func() (*genai.Content, error) {
				return callback(cctx)
			})
			if err != nil {
				return nil, err
			}
			if newContent != nil {
				return newContent, nil // Early exit
			}
		}
	}
	return nil, nil
}

// RunAfterAgentCallback runs the AfterAgentCallback for all plugins.
func (pm *PluginManager) RunAfterAgentCallback(cctx agent.Context) (*genai.Content, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.AfterAgentCallback()
		if callback != nil {
			newContent, err := callPlugin(cctx, plugin.Name(), "AfterAgentCallback", func() (*genai.Content, error) {
				return callback(cctx)
			})
			if err != nil {
				return nil, err
			}
			if newContent != nil {
				return newContent, nil // Early exit
			}
		}
	}
	return nil, nil
}

// RunOnAgentErrorCallback notifies every plugin that an error escaped an
// agent's run. Unlike the other callbacks it is best-effort notification: all
// plugins run in registration order and none can suppress the error. A panic
// from one callback is recovered so the remaining callbacks still run.
func (pm *PluginManager) RunOnAgentErrorCallback(cctx agent.Context, a agent.Agent, err error) {
	for _, plugin := range pm.plugins {
		callback := plugin.OnAgentErrorCallback()
		if callback == nil {
			continue
		}
		func() {
			// A panicking callback must not skip later plugins or replace the
			// original error; adk-python isolates each plugin the same way.
			defer func() {
				if r := recover(); r != nil {
					trace.SpanFromContext(cctx).RecordError(fmt.Errorf("plugin %q OnAgentErrorCallback panicked: %v", plugin.Name(), r))
				}
			}()
			callback(cctx, a, err)
		}()
	}
}

// RunBeforeToolCallback runs the BeforeToolCallback for all plugins.
func (pm *PluginManager) RunBeforeToolCallback(ctx agent.Context, tool tool.Tool, args map[string]any) (map[string]any, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.BeforeToolCallback()
		if callback != nil {
			newArgs, err := callback(ctx, tool, args)
			if err != nil {
				return nil, err
			}
			if newArgs != nil {
				return newArgs, nil // Early exit
			}
		}
	}
	return nil, nil
}

// RunAfterToolCallback runs the AfterToolCallback for all plugins.
func (pm *PluginManager) RunAfterToolCallback(ctx agent.Context, tool tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.AfterToolCallback()
		if callback != nil {
			newResult, err := callback(ctx, tool, args, result, err)
			if err != nil {
				return nil, err
			}
			if newResult != nil {
				return newResult, nil // Early exit
			}
		}
	}
	return nil, nil
}

// RunOnToolErrorCallback runs the OnToolErrorCallback for all plugins.
func (pm *PluginManager) RunOnToolErrorCallback(ctx agent.Context, tool tool.Tool, args map[string]any, err error) (map[string]any, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.OnToolErrorCallback()
		if callback != nil {
			newResult, err := callback(ctx, tool, args, err)
			if err != nil {
				return nil, err
			}
			if newResult != nil {
				return newResult, nil // Early exit
			}
		}
	}
	return nil, nil
}

// RunBeforeModelCallback runs the BeforeModelCallback for all plugins.
func (pm *PluginManager) RunBeforeModelCallback(cctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.BeforeModelCallback()
		if callback != nil {
			newResponse, err := callPlugin(cctx, plugin.Name(), "BeforeModelCallback", func() (*model.LLMResponse, error) {
				return callback(cctx, llmRequest)
			})
			if err != nil {
				return nil, err
			}
			if newResponse != nil {
				return newResponse, nil // Early exit
			}
		}
	}
	return nil, nil
}

// RunAfterModelCallback runs the AfterModelCallback for all plugins.
func (pm *PluginManager) RunAfterModelCallback(cctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.AfterModelCallback()
		if callback != nil {
			newResponse, err := callPlugin(cctx, plugin.Name(), "AfterModelCallback", func() (*model.LLMResponse, error) {
				return callback(cctx, llmResponse, llmResponseError)
			})
			if err != nil {
				return nil, err
			}
			if newResponse != nil {
				return newResponse, nil // Early exit
			}
		}
	}
	return nil, nil
}

// RunOnModelErrorCallback runs the OnModelErrorCallback for all plugins.
func (pm *PluginManager) RunOnModelErrorCallback(cctx agent.Context, llmRequest *model.LLMRequest, llmResponseError error) (*model.LLMResponse, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.OnModelErrorCallback()
		if callback != nil {
			newResponse, err := callPlugin(cctx, plugin.Name(), "OnModelErrorCallback", func() (*model.LLMResponse, error) {
				return callback(cctx, llmRequest, llmResponseError)
			})
			if err != nil {
				return nil, err
			}
			if newResponse != nil {
				return newResponse, nil // Early exit
			}
		}
	}
	return nil, nil
}

// Close calls the CloseFunc on all registered plugins, honoring the manager's
// configured CloseTimeout and ctx. It is safe to call on a nil PluginManager.
func (pm *PluginManager) Close(ctx context.Context) error {
	if pm == nil {
		return nil
	}
	return ClosePlugins(ctx, pm.plugins, pm.closeTimeout)
}

// ClosePlugins calls Close once on every unique, non-nil plugin in
// registration order, waiting up to closeTimeout (or 30s when non-positive)
// per plugin while respecting ctx. An error or timeout on one plugin is
// recorded and closing continues for the rest; all errors are joined via
// errors.Join.
func ClosePlugins(ctx context.Context, plugins []*plugin.Plugin, closeTimeout time.Duration) error {
	if ctx == nil {
		return errors.New("cannot close plugins: nil context")
	}
	timeout := closeTimeout
	if timeout <= 0 {
		timeout = defaultCloseTimeout
	}

	seen := make(map[*plugin.Plugin]struct{}, len(plugins))
	var errs []error
	for _, p := range plugins {
		if p == nil {
			continue
		}
		if _, ok := seen[p]; ok {
			continue
		}
		seen[p] = struct{}{}
		if err := ctx.Err(); err != nil {
			errs = append(errs, fmt.Errorf("error closing plugin '%s': %w", p.Name(), err))
			break
		}
		if err := closePlugin(ctx, p, timeout); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func closePlugin(ctx context.Context, p *plugin.Plugin, timeout time.Duration) error {
	pluginCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	done := make(chan error, 1)
	go func() {
		defer func() {
			if r := recover(); r != nil {
				done <- fmt.Errorf("panic of type %T", r)
			}
		}()
		done <- p.Close()
	}()

	select {
	case err := <-done:
		if err != nil {
			return fmt.Errorf("error closing plugin '%s': %w", p.Name(), err)
		}
		return nil
	case <-pluginCtx.Done():
		return fmt.Errorf("error closing plugin '%s': %w", p.Name(), pluginCtx.Err())
	}
}

func ToContext(ctx context.Context, cfg *PluginManager) context.Context {
	// TODO(kdroste): move to invocationContext?
	return context.WithValue(ctx, plugincontext.PluginManagerCtxKey, cfg)
}

// FromContext returns the PluginManager stored in ctx, or nil if there is none.
func FromContext(ctx context.Context) *PluginManager {
	m, _ := ctx.Value(plugincontext.PluginManagerCtxKey).(*PluginManager)
	return m
}

type inheritCtxKey struct{}

// WithInheritedPlugins marks ctx so that the next runner started with it keeps
// the plugin manager already in ctx when that runner has no plugins of its own.
// Only agenttool sets this mark, for the sub-runner it starts. Any other runner
// without plugins replaces the manager in ctx with its own empty one.
func WithInheritedPlugins(ctx context.Context) context.Context {
	return context.WithValue(ctx, inheritCtxKey{}, FromContext(ctx))
}

// TakeInheritedPlugins returns the plugin manager marked by
// WithInheritedPlugins, or nil, and a ctx with the mark cleared, so that the
// mark applies to one runner only and not to runners started further down.
func TakeInheritedPlugins(ctx context.Context) (context.Context, *PluginManager) {
	pm, ok := ctx.Value(inheritCtxKey{}).(*PluginManager)
	if !ok {
		return ctx, nil
	}
	return context.WithValue(ctx, inheritCtxKey{}, (*PluginManager)(nil)), pm
}
