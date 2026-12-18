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

// Package plugin provides lifecycle hooks that observe and intercept an agent
// run, exposing Before*/After* callbacks for the run, agent, model, and tool
// stages.
package plugin

import (
	"context"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/plugininternal/plugincontext"
	"google.golang.org/adk/v2/session"
)

// Config configures a [Plugin], supplying its name and the lifecycle callbacks
// it registers for the run, agent, model, and tool stages.
type Config struct {
	Name string

	OnUserMessageCallback OnUserMessageCallback

	OnEventCallback OnEventCallback

	BeforeRunCallback BeforeRunCallback
	AfterRunCallback  AfterRunCallback

	BeforeAgentCallback  agent.BeforeAgentCallback
	AfterAgentCallback   agent.AfterAgentCallback
	OnAgentErrorCallback OnAgentErrorCallback

	OnRunErrorCallback OnRunErrorCallback

	BeforeModelCallback  llmagent.BeforeModelCallback
	AfterModelCallback   llmagent.AfterModelCallback
	OnModelErrorCallback llmagent.OnModelErrorCallback

	BeforeToolCallback  llmagent.BeforeToolCallback
	AfterToolCallback   llmagent.AfterToolCallback
	OnToolErrorCallback llmagent.OnToolErrorCallback

	CloseFunc func() error
}

// New creates a [Plugin] from cfg.
func New(cfg Config) (*Plugin, error) {
	p := &Plugin{
		name:                  cfg.Name,
		onUserMessageCallback: cfg.OnUserMessageCallback,
		onEventCallback:       cfg.OnEventCallback,
		beforeRunCallback:     cfg.BeforeRunCallback,
		afterRunCallback:      cfg.AfterRunCallback,
		beforeAgentCallback:   cfg.BeforeAgentCallback,
		afterAgentCallback:    cfg.AfterAgentCallback,
		onAgentErrorCallback:  cfg.OnAgentErrorCallback,
		onRunErrorCallback:    cfg.OnRunErrorCallback,
		beforeModelCallback:   cfg.BeforeModelCallback,
		afterModelCallback:    cfg.AfterModelCallback,
		onModelErrorCallback:  cfg.OnModelErrorCallback,
		beforeToolCallback:    cfg.BeforeToolCallback,
		afterToolCallback:     cfg.AfterToolCallback,
		onToolErrorCallback:   cfg.OnToolErrorCallback,
		closeFunc:             cfg.CloseFunc,
	}

	// Ensure closeFunc is never nil so p.Close() doesn't panic
	if p.closeFunc == nil {
		p.closeFunc = func() error {
			return nil
		}
	}

	return p, nil
}

// Plugin holds a set of lifecycle callbacks that observe and intercept an agent
// run. Create one with [New].
type Plugin struct {
	name string

	onUserMessageCallback OnUserMessageCallback
	onEventCallback       OnEventCallback

	beforeRunCallback BeforeRunCallback
	afterRunCallback  AfterRunCallback

	beforeAgentCallback agent.BeforeAgentCallback
	afterAgentCallback  agent.AfterAgentCallback

	onAgentErrorCallback OnAgentErrorCallback

	onRunErrorCallback OnRunErrorCallback

	beforeModelCallback  llmagent.BeforeModelCallback
	afterModelCallback   llmagent.AfterModelCallback
	onModelErrorCallback llmagent.OnModelErrorCallback

	beforeToolCallback  llmagent.BeforeToolCallback
	afterToolCallback   llmagent.AfterToolCallback
	onToolErrorCallback llmagent.OnToolErrorCallback

	closeFunc func() error
}

// Name returns the name of the plugin.
func (p *Plugin) Name() string {
	return p.name
}

// Close safely calls the internal close function.
func (p *Plugin) Close() error {
	return p.closeFunc()
}

// --- Accessors ---

// OnUserMessageCallback returns the plugin's OnUserMessageCallback.
func (p *Plugin) OnUserMessageCallback() OnUserMessageCallback {
	return p.onUserMessageCallback
}

// OnEventCallback returns the plugin's OnEventCallback.
func (p *Plugin) OnEventCallback() OnEventCallback {
	return p.onEventCallback
}

// BeforeRunCallback returns the plugin's BeforeRunCallback.
func (p *Plugin) BeforeRunCallback() BeforeRunCallback {
	return p.beforeRunCallback
}

// AfterRunCallback returns the plugin's AfterRunCallback.
func (p *Plugin) AfterRunCallback() AfterRunCallback {
	return p.afterRunCallback
}

// BeforeAgentCallback returns the plugin's BeforeAgentCallback.
func (p *Plugin) BeforeAgentCallback() agent.BeforeAgentCallback {
	return p.beforeAgentCallback
}

// AfterAgentCallback returns the plugin's AfterAgentCallback.
func (p *Plugin) AfterAgentCallback() agent.AfterAgentCallback {
	return p.afterAgentCallback
}

// OnAgentErrorCallback returns the plugin's OnAgentErrorCallback.
func (p *Plugin) OnAgentErrorCallback() OnAgentErrorCallback {
	return p.onAgentErrorCallback
}

// OnRunErrorCallback returns the plugin's OnRunErrorCallback.
func (p *Plugin) OnRunErrorCallback() OnRunErrorCallback {
	return p.onRunErrorCallback
}

// BeforeModelCallback returns the plugin's BeforeModelCallback.
func (p *Plugin) BeforeModelCallback() llmagent.BeforeModelCallback {
	return p.beforeModelCallback
}

// AfterModelCallback returns the plugin's AfterModelCallback.
func (p *Plugin) AfterModelCallback() llmagent.AfterModelCallback {
	return p.afterModelCallback
}

// OnModelErrorCallback returns the plugin's OnModelErrorCallback.
func (p *Plugin) OnModelErrorCallback() llmagent.OnModelErrorCallback {
	return p.onModelErrorCallback
}

// BeforeToolCallback returns the plugin's BeforeToolCallback.
func (p *Plugin) BeforeToolCallback() llmagent.BeforeToolCallback {
	return p.beforeToolCallback
}

// AfterToolCallback returns the plugin's AfterToolCallback.
func (p *Plugin) AfterToolCallback() llmagent.AfterToolCallback {
	return p.afterToolCallback
}

// OnToolErrorCallback returns the plugin's OnToolErrorCallback.
func (p *Plugin) OnToolErrorCallback() llmagent.OnToolErrorCallback {
	return p.onToolErrorCallback
}

// OnUserMessageCallback is invoked when the user sends a message to Run, and may
// return a replacement message. The replacement is what the session stores and
// what InvocationContext.UserContent returns. The user message does not pass
// through [OnEventCallback], and RunLive bypasses this callback. See
// examples/redaction for redacting both user messages and agent events before
// they are stored.
type OnUserMessageCallback func(agent.InvocationContext, *genai.Content) (*genai.Content, error)

// BeforeRunCallback is invoked before a run starts, and may return content that
// short-circuits the run.
type BeforeRunCallback func(agent.InvocationContext) (*genai.Content, error)

// AfterRunCallback is invoked once after a run that did not fail, for
// finalization. On a failed run no plugin's AfterRunCallback is invoked and
// OnRunErrorCallback is invoked instead, matching adk-python, which runs
// after_run only when the run raised no error; a plugin that cleans up per-run
// state must do so in both. A run ended by the caller canceling its context,
// or by its deadline passing, is not a failure, so AfterRunCallback is invoked
// for it, matching the suppression OnAgentErrorCallback applies. This applies
// to Run and RunLive alike.
//
// A returned error is a run error. Every plugin's AfterRunCallback still runs,
// the errors, joined, are yielded to the caller, and they are reported to
// OnRunErrorCallback. When they cannot be yielded, because the caller stopped
// reading early or a live run's stream has ended, they are recorded on the
// invocation span.
type AfterRunCallback func(agent.InvocationContext) error

// OnAgentErrorCallback is invoked when an error escapes an agent's run. It is
// notification-only: callbacks are called in registration order and the error
// is yielded to the caller unchanged.
//
// a is the agent that failed. It may be the embedded agent implementation
// rather than the value returned by a constructor, so use a.Name() to identify
// it. ctx is the callback context for the invocation; it does not expose the
// agent (ctx.Agent() returns nil). State changes made through ctx are not
// persisted. Artifact saves through ctx.Artifacts() are written to the artifact
// service, but no ArtifactDelta records them.
//
// A callback reports its own failure by returning an error. That does not stop
// the remaining callbacks or replace the agent's error, which is still yielded,
// matching adk-python's on_agent_error_callback; the callback's error is
// recorded on the invocation span. An error is compared against the failing
// agent's own context: when that context is done, a cancellation or deadline
// error is not reported, matching adk-python's handling of task cancellation —
// and that covers a deadline a parent agent or a workflow node imposed on it,
// since that deadline lives on the agent's own context. The context's
// cancellation cause, or any error wrapping it, is suppressed too, because
// errors.Is cannot tell an echo of the cancellation from an unrelated failure
// that wraps it; a caller that cancels with a cause should use an error value
// it owns. Errors that escape while the agent's context is still live are
// reported. Callbacks may be invoked concurrently by parallel sub-agents and
// must be safe for concurrent use. An error from a sub-agent is reported once for each ancestor
// as it propagates, matching adk-python; callbacks that count failures should
// dedupe with errors.Is because ancestors wrap the child's error. On RunLive,
// the runner invokes it at most once per run, for the first error the live
// agent returns or yields; errors raised by the runner itself, such as an
// OnEventCallback or session append failure, are not reported to it.
type OnAgentErrorCallback func(ctx agent.Context, a agent.Agent, err error) error

// OnRunErrorCallback is invoked when a run failed, an AfterRunCallback
// returned an error, or post-invocation compaction failed. It fires at most
// once per run, at the end of the run, with err set to:
//   - on a failed run, the run's first error itself: the same value
//     OnAgentErrorCallback received when the error escaped an agent;
//   - when AfterRunCallbacks failed, their errors, each naming its plugin,
//     joined by errors.Join (use errors.Is or errors.As to look for one);
//   - when compaction failed, the compaction error.
//
// On a failed run no AfterRunCallback is invoked, so this is the place to clean
// up per-run state then. The other two cases follow a run that did not fail,
// after every AfterRunCallback, so a plugin then sees both callbacks.
// Compaction is skipped when an AfterRunCallback fails, so those two are never
// both reported. A run ended by the caller canceling its context, or by its
// deadline passing, is not a failure.
//
// It is notification-only: callbacks are called in registration order and the
// errors still reach the caller. Callbacks may be invoked concurrently by
// nested runs and must be safe for concurrent use.
type OnRunErrorCallback func(ctx agent.InvocationContext, err error)

// OnEventCallback is invoked for each event, and may return a replacement event.
// The replacement is what the caller receives and, for non-partial events, what
// the session stores.
type OnEventCallback func(agent.InvocationContext, *session.Event) (*session.Event, error)

// pluginLister decouples package plugin from internal/plugininternal to avoid
// an import cycle. Unlike adk-python, which exposes
// invocation_context.plugin_manager directly (invocation_context.py:224), Go
// keeps PluginManager internal and exposes the active plugins through ctx so
// agent.InvocationContext stays backward-compatible.
type pluginLister interface {
	Plugins() []*Plugin
}

// FromContext returns a shallow copy of the plugins active on the runner
// driving ctx, in registration order. It returns nil if ctx is nil or carries
// no plugins.
//
// Custom agents that run models or tools outside ADK's built-in LLM loop can
// pass an [agent.InvocationContext], an [agent.Context], or any context derived
// from them to FromContext and invoke callbacks (such as model and tool hooks)
// on the runner's plugins without requiring callers to register plugins
// separately.
//
// FromContext is safe for concurrent use. The runner owns the returned plugins'
// lifecycle; callers must not call [Plugin.Close] on them.
func FromContext(ctx context.Context) []*Plugin {
	if ctx == nil {
		return nil
	}
	pm, ok := ctx.Value(plugincontext.PluginManagerCtxKey).(pluginLister)
	if !ok {
		return nil
	}
	return pm.Plugins()
}
