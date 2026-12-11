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
	"slices"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/plugininternal/plugincontext"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

// BeforeRunReplyKey identifies persisted replies that bypassed agent execution.
const BeforeRunReplyKey = "adk:before_run_reply"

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

// RunOnUserMessageCallback runs the OnUserMessageCallback for all plugins.
func (pm *PluginManager) RunOnUserMessageCallback(cctx agent.InvocationContext, userMessage *genai.Content) (*genai.Content, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.OnUserMessageCallback()
		if callback != nil {
			newContent, err := callback(cctx, userMessage)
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
			newContent, err := callback(cctx)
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

// RunAfterRunCallback ends the plugin lifecycle of a run. runErr is the error
// that ended the run, or nil for a run that succeeded or that the caller
// canceled.
//
// When runErr is nil, every plugin's AfterRunCallback runs, even after one
// returns an error, so one plugin's failure does not skip another's cleanup.
// When runErr is non-nil, no AfterRunCallback runs, matching adk-python, which
// runs after_run only when run_error is None.
//
// When runErr or any AfterRunCallback's error is non-nil, every plugin's
// OnRunErrorCallback is notified (see RunOnRunErrorCallback) with whichever is
// set: since AfterRunCallbacks run only when runErr is nil, never both. A
// failed run's error is passed as is, so a plugin can match it by identity
// against the error OnAgentErrorCallback received.
//
// It returns only the AfterRunCallback errors, joined and each naming its
// plugin: runErr has already reached the caller.
func (pm *PluginManager) RunAfterRunCallback(ictx agent.InvocationContext, runErr error) error {
	var errs []error
	if runErr == nil {
		for _, plugin := range pm.plugins {
			callback := plugin.AfterRunCallback()
			if callback == nil {
				continue
			}
			if err := callback(ictx); err != nil {
				errs = append(errs, fmt.Errorf("plugin %q AfterRunCallback failed: %w", plugin.Name(), err))
			}
		}
	}
	afterRunErr := errors.Join(errs...)
	if runErr != nil {
		pm.RunOnRunErrorCallback(ictx, runErr)
	} else if afterRunErr != nil {
		pm.RunOnRunErrorCallback(ictx, afterRunErr)
	}
	return afterRunErr
}

// RunOnRunErrorCallback notifies every plugin's OnRunErrorCallback, in
// registration order, that err ended a run. It is notification-only: err still
// reaches the caller. The runner calls it directly for an error raised after
// RunAfterRunCallback, such as a post-invocation compaction failure.
func (pm *PluginManager) RunOnRunErrorCallback(ictx agent.InvocationContext, err error) {
	for _, plugin := range pm.plugins {
		if callback := plugin.OnRunErrorCallback(); callback != nil {
			callback(ictx, err)
		}
	}
}

// RunOnEventCallback runs the OnEventCallback for all plugins.
func (pm *PluginManager) RunOnEventCallback(cctx agent.InvocationContext, event *session.Event) (*session.Event, error) {
	for _, plugin := range pm.plugins {
		callback := plugin.OnEventCallback()
		if callback != nil {
			newEvent, err := callback(cctx, event)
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
			newContent, err := callback(cctx)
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
			newContent, err := callback(cctx)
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
// plugins run in registration order, even after one returns an error, and none
// can suppress or replace the agent's error. The callbacks' own errors are
// returned joined, each naming its plugin, for the caller to record.
func (pm *PluginManager) RunOnAgentErrorCallback(cctx agent.Context, a agent.Agent, err error) error {
	var errs []error
	for _, plugin := range pm.plugins {
		callback := plugin.OnAgentErrorCallback()
		if callback == nil {
			continue
		}
		if cerr := callback(cctx, a, err); cerr != nil {
			errs = append(errs, fmt.Errorf("plugin %q OnAgentErrorCallback failed: %w", plugin.Name(), cerr))
		}
	}
	return errors.Join(errs...)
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
			newResponse, err := callback(cctx, llmRequest)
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
			newResponse, err := callback(cctx, llmResponse, llmResponseError)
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
			newResponse, err := callback(cctx, llmRequest, llmResponseError)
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

// Close calls the CloseFunc on all registered plugins.
func (pm *PluginManager) Close() error {
	var errors []error
	for _, plugin := range pm.plugins {
		if err := plugin.Close(); err != nil {
			errors = append(errors, fmt.Errorf("error closing plugin '%s': %w", plugin.Name(), err))
		}
	}
	if len(errors) > 0 {
		return fmt.Errorf("failed to close plugins: %v", errors)
	}
	return nil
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
