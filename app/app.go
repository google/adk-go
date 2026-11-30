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

package app

import (
	"errors"
	"fmt"
	"reflect"
	"slices"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session/compaction"
	"google.golang.org/adk/v2/workflow"
)

// ErrInvalidApp is wrapped by errors returned when an application name or
// configuration is invalid, including errors from [ValidateName] and [New].
var ErrInvalidApp = errors.New("invalid app configuration")

func isASCIILetter(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

func isASCIIDigit(b byte) bool {
	return b >= '0' && b <= '9'
}

func isAppNameByte(b byte) bool {
	return isASCIILetter(b) || isASCIIDigit(b) || b == '_' || b == '-'
}

func hasValidAppNameAlphabet(name string) bool {
	if len(name) == 0 || !isASCIILetter(name[0]) {
		return false
	}
	for i := 1; i < len(name); i++ {
		if !isAppNameByte(name[i]) {
			return false
		}
	}
	return true
}

// ValidateName reports whether name is a valid ADK application identifier.
//
// A valid name is non-empty, starts with an ASCII letter ('a'-'z' or 'A'-'Z'),
// contains only ASCII letters, ASCII digits ('0'-'9'), underscores ('_'), or
// hyphens ('-'), and is not the reserved name "user" (case-sensitive).
//
// On failure, ValidateName returns an error wrapping [ErrInvalidApp]. It has
// no side effects and is safe for concurrent use.
func ValidateName(name string) error {
	// Every byte is checked, so a trailing '\n' is rejected too.
	if !hasValidAppNameAlphabet(name) {
		return fmt.Errorf("%w: invalid app name %q: must start with a letter and consist only of letters, digits, underscores, and hyphens", ErrInvalidApp, name)
	}
	if name == "user" {
		return fmt.Errorf("%w: app name cannot be %q: reserved for end-user input", ErrInvalidApp, "user")
	}
	return nil
}

// Config configures an [App] created by [New].
//
// Name must satisfy [ValidateName], and exactly one of Agent or Node must be
// non-nil (typed-nil interface values are rejected). The zero value of Config
// is not valid for [New].
type Config struct {
	// Name is the application identifier; it must satisfy [ValidateName].
	Name string

	// Agent is the root agent for the application. Mutually exclusive with Node;
	// must not be a typed-nil value.
	Agent agent.Agent

	// Node is the root workflow node for the application. Mutually exclusive
	// with Agent; must not be a typed-nil value, and its Name() must be
	// non-empty and not "user".
	Node workflow.Node

	// Plugins are application-wide plugins, in the order they apply. Every
	// element must be non-nil. An empty slice is normalized to nil. [New]
	// does not compare plugin names.
	Plugins []*plugin.Plugin

	// Compaction enables context compaction for sessions driven by this App.
	// Nil disables compaction.
	//
	// EXPERIMENTAL: Config.Compaction is experimental; its API and behavior may change or be removed in a later version.
	Compaction *compaction.Config

	// ContextCache enables explicit context caching for LLM agents driven by
	// this App. Nil disables context caching.
	//
	// EXPERIMENTAL: Config.ContextCache is experimental; its API and behavior may change or be removed in a later version.
	ContextCache *model.ContextCacheConfig

	// Resumable enables resumable invocations for this App.
	//
	// EXPERIMENTAL: Config.Resumable is experimental; its API and behavior may change or be removed in a later version.
	Resumable bool
}

// App is an immutable application definition holding a validated name, one
// root agent or workflow node, and optional application-wide settings.
//
// Construct an App with [New]. The zero value of App has an empty name and no
// root, and its accessors, like those of a nil *App, return zero values.
//
// App is safe for concurrent use by multiple goroutines once constructed by
// [New].
type App struct {
	name         string
	agent        agent.Agent
	node         workflow.Node
	plugins      []*plugin.Plugin
	compaction   *compaction.Config
	contextCache *model.ContextCacheConfig
	resumable    bool
}

func isNilInterface(v any) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Pointer, reflect.Func, reflect.Interface, reflect.Slice, reflect.Map, reflect.Chan:
		return rv.IsNil()
	default:
		return false
	}
}

// New validates cfg and returns an immutable [*App].
//
// Validation runs in order:
//  1. [ValidateName](cfg.Name) must succeed.
//  2. Exactly one of cfg.Agent or cfg.Node must be non-nil (typed-nil
//     interface values are rejected), and if cfg.Node is set, cfg.Node.Name()
//     must be non-empty and not "user".
//  3. Every element of cfg.Plugins must be non-nil (an empty slice is
//     normalized to nil).
//  4. If cfg.Compaction is non-nil, cfg.Compaction.Validate() must succeed.
//  5. If cfg.ContextCache is non-nil, cfg.ContextCache.Validate() must succeed.
//
// On success, New defensively copies cfg.Plugins, cfg.Compaction, and
// cfg.ContextCache so later caller mutations to cfg do not affect the
// returned App. New does not modify cfg and returns (nil, err) wrapping
// [ErrInvalidApp] on any validation failure. Safe for concurrent use.
func New(cfg Config) (*App, error) {
	if err := ValidateName(cfg.Name); err != nil {
		return nil, err
	}
	if isNilInterface(cfg.Agent) && isNilInterface(cfg.Node) {
		return nil, fmt.Errorf("%w: root Agent or Node must be provided", ErrInvalidApp)
	}
	if cfg.Agent != nil && cfg.Node != nil {
		return nil, fmt.Errorf("%w: only one of Agent or Node may be provided", ErrInvalidApp)
	}
	// Empty and reserved "user" node names are rejected here, when the App is
	// built, rather than when it first runs.
	if cfg.Node != nil && cfg.Node.Name() == "" {
		return nil, fmt.Errorf("%w: node name must not be empty", ErrInvalidApp)
	}
	if cfg.Node != nil && cfg.Node.Name() == "user" {
		return nil, fmt.Errorf("%w: node name cannot be %q: reserved for end-user input", ErrInvalidApp, "user")
	}

	for i, p := range cfg.Plugins {
		if p == nil {
			return nil, fmt.Errorf("%w: plugin at index %d must not be nil", ErrInvalidApp, i)
		}
	}
	if cfg.Compaction != nil {
		if err := cfg.Compaction.Validate(); err != nil {
			return nil, fmt.Errorf("%w: invalid Compaction: %w", ErrInvalidApp, err)
		}
	}
	if cfg.ContextCache != nil {
		if err := cfg.ContextCache.Validate(); err != nil {
			return nil, fmt.Errorf("%w: invalid ContextCache: %w", ErrInvalidApp, err)
		}
	}

	var plugins []*plugin.Plugin
	if len(cfg.Plugins) > 0 {
		plugins = slices.Clone(cfg.Plugins)
	}
	var compactionCfg *compaction.Config
	if cfg.Compaction != nil {
		cp := *cfg.Compaction
		compactionCfg = &cp
	}

	return &App{
		name:         cfg.Name,
		agent:        cfg.Agent,
		node:         cfg.Node,
		plugins:      plugins,
		compaction:   compactionCfg,
		contextCache: llminternal.CloneContextCacheConfig(cfg.ContextCache),
		resumable:    cfg.Resumable,
	}, nil
}

// Name returns the validated application identifier, or "" if a is nil or zero.
func (a *App) Name() string {
	if a == nil {
		return ""
	}
	return a.name
}

// Agent returns the root agent, or nil if a is nil or Node-rooted.
func (a *App) Agent() agent.Agent {
	if a == nil {
		return nil
	}
	return a.agent
}

// Node returns the root workflow node, or nil if a is nil or Agent-rooted.
func (a *App) Node() workflow.Node {
	if a == nil {
		return nil
	}
	return a.node
}

// Plugins returns a copy of the application's plugins, or nil if a is nil or has no plugins.
func (a *App) Plugins() []*plugin.Plugin {
	if a == nil || len(a.plugins) == 0 {
		return nil
	}
	return slices.Clone(a.plugins)
}

// Compaction returns a copy of the application's compaction configuration, or nil if disabled.
//
// EXPERIMENTAL: App.Compaction is experimental; its API and behavior may change or be removed in a later version.
func (a *App) Compaction() *compaction.Config {
	if a == nil || a.compaction == nil {
		return nil
	}
	cp := *a.compaction
	return &cp
}

// ContextCache returns a copy of the application's context cache configuration, or nil if disabled.
//
// EXPERIMENTAL: App.ContextCache is experimental; its API and behavior may change or be removed in a later version.
func (a *App) ContextCache() *model.ContextCacheConfig {
	if a == nil || a.contextCache == nil {
		return nil
	}
	return llminternal.CloneContextCacheConfig(a.contextCache)
}

// Resumable reports whether resumable invocations are enabled for this App.
//
// EXPERIMENTAL: App.Resumable is experimental; its API and behavior may change or be removed in a later version.
func (a *App) Resumable() bool {
	if a == nil {
		return false
	}
	return a.resumable
}
