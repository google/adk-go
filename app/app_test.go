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

package app_test

import (
	"errors"
	"iter"
	"net/http"
	"sync"
	"testing"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/app"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
	"google.golang.org/adk/v2/workflow"
)

func newTestAgent(t *testing.T, name string) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{Name: name})
	if err != nil {
		t.Fatalf("agent.New(%q) error = %v", name, err)
	}
	return a
}

func newTestNode(name string) workflow.Node {
	return workflow.NewFunctionNode(name, func(agent.Context, any) (any, error) {
		return nil, nil
	}, workflow.NodeConfig{})
}

func newTestPlugin(t *testing.T, name string) *plugin.Plugin {
	t.Helper()
	p, err := plugin.New(plugin.Config{Name: name})
	if err != nil {
		t.Fatalf("plugin.New(%q) error = %v", name, err)
	}
	return p
}

func TestValidateName_ValidBoundaries(t *testing.T) {
	t.Parallel()

	validNames := []string{
		"a",
		"z",
		"A",
		"Z",
		"a0",
		"a9",
		"my_app",
		"my-app",
		"a1_b2-c3",
		"User",
		"users",
		"user_1",
		"USER",
	}

	for _, name := range validNames {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			if err := app.ValidateName(name); err != nil {
				t.Errorf("ValidateName(%q) error = %v, want nil", name, err)
			}
		})
	}
}

func TestValidateName_RejectsInvalidAlphabet(t *testing.T) {
	t.Parallel()

	tests := []struct {
		label   string
		name    string
		wantErr string
	}{
		{
			label:   "empty",
			name:    "",
			wantErr: `invalid app configuration: invalid app name "": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "leading_zero",
			name:    "0app",
			wantErr: `invalid app configuration: invalid app name "0app": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "leading_nine",
			name:    "9app",
			wantErr: `invalid app configuration: invalid app name "9app": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "leading_underscore",
			name:    "_app",
			wantErr: `invalid app configuration: invalid app name "_app": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "leading_hyphen",
			name:    "-app",
			wantErr: `invalid app configuration: invalid app name "-app": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "before_A",
			name:    "@app",
			wantErr: `invalid app configuration: invalid app name "@app": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "after_Z",
			name:    "[app",
			wantErr: `invalid app configuration: invalid app name "[app": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "before_a",
			name:    "`app",
			wantErr: "invalid app configuration: invalid app name \"`app\": must start with a letter and consist only of letters, digits, underscores, and hyphens",
		},
		{
			label:   "after_z",
			name:    "{app",
			wantErr: `invalid app configuration: invalid app name "{app": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "before_0_tail",
			name:    "a/",
			wantErr: `invalid app configuration: invalid app name "a/": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "after_9_tail",
			name:    "a:",
			wantErr: `invalid app configuration: invalid app name "a:": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "before_A_tail",
			name:    "a@",
			wantErr: `invalid app configuration: invalid app name "a@": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "after_Z_tail",
			name:    "a[",
			wantErr: `invalid app configuration: invalid app name "a[": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "before_a_tail",
			name:    "a`",
			wantErr: "invalid app configuration: invalid app name \"a`\": must start with a letter and consist only of letters, digits, underscores, and hyphens",
		},
		{
			label:   "after_z_tail",
			name:    "a{",
			wantErr: `invalid app configuration: invalid app name "a{": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "dot",
			name:    "a.",
			wantErr: `invalid app configuration: invalid app name "a.": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "space",
			name:    "my app",
			wantErr: `invalid app configuration: invalid app name "my app": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "forward_slash",
			name:    "nested/path",
			wantErr: `invalid app configuration: invalid app name "nested/path": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "backslash",
			name:    `windows\path`,
			wantErr: `invalid app configuration: invalid app name "windows\\path": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "traversal",
			name:    "../escape",
			wantErr: `invalid app configuration: invalid app name "../escape": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "nul_byte",
			name:    "app\x00",
			wantErr: "invalid app configuration: invalid app name \"app\\x00\": must start with a letter and consist only of letters, digits, underscores, and hyphens",
		},
		{
			label:   "tab",
			name:    "app\t",
			wantErr: "invalid app configuration: invalid app name \"app\\t\": must start with a letter and consist only of letters, digits, underscores, and hyphens",
		},
		{
			label:   "carriage_return",
			name:    "app\r",
			wantErr: "invalid app configuration: invalid app name \"app\\r\": must start with a letter and consist only of letters, digits, underscores, and hyphens",
		},
		{
			label:   "non_ascii_leading",
			name:    "äpp",
			wantErr: `invalid app configuration: invalid app name "äpp": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			label:   "non_ascii_tail",
			name:    "app_é",
			wantErr: `invalid app configuration: invalid app name "app_é": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.label, func(t *testing.T) {
			t.Parallel()
			err := app.ValidateName(tc.name)
			if !errors.Is(err, app.ErrInvalidApp) {
				t.Fatalf("ValidateName(%q) error = %v, want error wrapping ErrInvalidApp", tc.name, err)
			}
			if got := err.Error(); got != tc.wantErr {
				t.Errorf("ValidateName(%q) error = %q, want %q", tc.name, got, tc.wantErr)
			}
		})
	}
}

func TestValidateName_RejectsTrailingNewline(t *testing.T) {
	t.Parallel()

	const wantErr = `invalid app configuration: invalid app name "app\n": must start with a letter and consist only of letters, digits, underscores, and hyphens`

	err := app.ValidateName("app\n")
	if !errors.Is(err, app.ErrInvalidApp) {
		t.Fatalf("ValidateName(\"app\\n\") error = %v, want error wrapping ErrInvalidApp", err)
	}
	if got := err.Error(); got != wantErr {
		t.Errorf("ValidateName(\"app\\n\") error = %q, want %q", got, wantErr)
	}

	root := newTestAgent(t, "root")
	gotApp, err := app.New(app.Config{Name: "app\n", Agent: root})
	if gotApp != nil {
		t.Errorf("New(Name=\"app\\n\") = %v, want nil", gotApp)
	}
	if !errors.Is(err, app.ErrInvalidApp) {
		t.Fatalf("New(Name=\"app\\n\") error = %v, want error wrapping ErrInvalidApp", err)
	}
	if got := err.Error(); got != wantErr {
		t.Errorf("New(Name=\"app\\n\") error = %q, want %q", got, wantErr)
	}
}

func TestValidateName_RejectsReservedUserAfterAlphabet(t *testing.T) {
	t.Parallel()

	const wantReserved = `invalid app configuration: app name cannot be "user": reserved for end-user input`
	err := app.ValidateName("user")
	if !errors.Is(err, app.ErrInvalidApp) {
		t.Fatalf("ValidateName(\"user\") error = %v, want error wrapping ErrInvalidApp", err)
	}
	if got := err.Error(); got != wantReserved {
		t.Errorf("ValidateName(\"user\") error = %q, want %q", got, wantReserved)
	}

	root := newTestAgent(t, "root")
	gotApp, err := app.New(app.Config{Name: "user", Agent: root})
	if gotApp != nil {
		t.Errorf("New(Name=\"user\") = %v, want nil", gotApp)
	}
	if !errors.Is(err, app.ErrInvalidApp) {
		t.Fatalf("New(Name=\"user\") error = %v, want error wrapping ErrInvalidApp", err)
	}
	if got := err.Error(); got != wantReserved {
		t.Errorf("New(Name=\"user\") error = %q, want %q", got, wantReserved)
	}

	const wantAlphabet = `invalid app configuration: invalid app name "user!": must start with a letter and consist only of letters, digits, underscores, and hyphens`
	err = app.ValidateName("user!")
	if !errors.Is(err, app.ErrInvalidApp) {
		t.Fatalf("ValidateName(\"user!\") error = %v, want error wrapping ErrInvalidApp", err)
	}
	if got := err.Error(); got != wantAlphabet {
		t.Errorf("ValidateName(\"user!\") error = %q, want %q", got, wantAlphabet)
	}
}

func TestNew_ValidationOrderAndRootExclusivity(t *testing.T) {
	t.Parallel()

	a := newTestAgent(t, "root_agent")
	n := newTestNode("root_node")

	tests := []struct {
		name    string
		cfg     app.Config
		wantErr string
	}{
		{
			name:    "empty_config_checks_name_before_root",
			cfg:     app.Config{},
			wantErr: `invalid app configuration: invalid app name "": must start with a letter and consist only of letters, digits, underscores, and hyphens`,
		},
		{
			name:    "missing_root",
			cfg:     app.Config{Name: "my_app"},
			wantErr: "invalid app configuration: root Agent or Node must be provided",
		},
		{
			name:    "both_agent_and_node",
			cfg:     app.Config{Name: "my_app", Agent: a, Node: n},
			wantErr: "invalid app configuration: only one of Agent or Node may be provided",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := app.New(tc.cfg)
			if got != nil {
				t.Errorf("New() = %v, want nil", got)
			}
			if !errors.Is(err, app.ErrInvalidApp) {
				t.Fatalf("New() error = %v, want error wrapping ErrInvalidApp", err)
			}
			if err.Error() != tc.wantErr {
				t.Errorf("New() error = %q, want %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestNew_RejectsEmptyNodeName(t *testing.T) {
	t.Parallel()

	const wantErr = "invalid app configuration: node name must not be empty"

	got, err := app.New(app.Config{
		Name: "my_app",
		Node: newTestNode(""),
	})
	if got != nil {
		t.Errorf("New() = %v, want nil", got)
	}
	if !errors.Is(err, app.ErrInvalidApp) {
		t.Fatalf("New() error = %v, want error wrapping ErrInvalidApp", err)
	}
	if err.Error() != wantErr {
		t.Errorf("New() error = %q, want %q", err.Error(), wantErr)
	}
}

func TestNew_RejectsReservedUserNodeName(t *testing.T) {
	t.Parallel()

	const wantErr = `invalid app configuration: node name cannot be "user": reserved for end-user input`

	got, err := app.New(app.Config{
		Name: "my_app",
		Node: workflow.NewFunctionNode("user", func(agent.Context, any) (any, error) {
			return nil, nil
		}, workflow.NodeConfig{}),
	})
	if got != nil {
		t.Errorf("New() = %v, want nil", got)
	}
	if !errors.Is(err, app.ErrInvalidApp) {
		t.Fatalf("New() error = %v, want error wrapping ErrInvalidApp", err)
	}
	if err.Error() != wantErr {
		t.Errorf("New() error = %q, want %q", err.Error(), wantErr)
	}
}

func TestNew_RejectsInvalidOptionalConfigs(t *testing.T) {
	t.Parallel()

	root := newTestAgent(t, "root")
	p0 := newTestPlugin(t, "p0")

	tests := []struct {
		name    string
		cfg     app.Config
		wantErr string
	}{
		{
			name: "nil_plugin_element",
			cfg: app.Config{
				Name:    "my_app",
				Agent:   root,
				Plugins: []*plugin.Plugin{p0, nil},
			},
			wantErr: "invalid app configuration: plugin at index 1 must not be nil",
		},
		{
			name: "invalid_compaction",
			cfg: app.Config{
				Name:       "my_app",
				Agent:      root,
				Compaction: &compaction.Config{},
			},
			wantErr: "invalid app configuration: invalid Compaction: no compaction strategy is enabled, set CompactionInterval or TokenThreshold (or leave the whole config nil to disable compaction)",
		},
		{
			name: "invalid_context_cache",
			cfg: app.Config{
				Name:         "my_app",
				Agent:        root,
				ContextCache: &model.ContextCacheConfig{CacheIntervals: 101},
			},
			wantErr: "invalid app configuration: invalid ContextCache: CacheIntervals must be between 1 and 100, or 0 for the default, got 101",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := app.New(tc.cfg)
			if got != nil {
				t.Errorf("New() = %v, want nil", got)
			}
			if !errors.Is(err, app.ErrInvalidApp) {
				t.Fatalf("New() error = %v, want error wrapping ErrInvalidApp", err)
			}
			if err.Error() != tc.wantErr {
				t.Errorf("New() error = %q, want %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestApp_DefaultsAndNilZeroSafety(t *testing.T) {
	t.Parallel()

	rootAgent := newTestAgent(t, "root_agent")
	agentApp, err := app.New(app.Config{Name: "agent_app", Agent: rootAgent})
	if err != nil {
		t.Fatalf("New(agent_app) error = %v", err)
	}
	if got := agentApp.Name(); got != "agent_app" {
		t.Errorf("agentApp.Name() = %q, want %q", got, "agent_app")
	}
	if got := agentApp.Agent(); got != rootAgent {
		t.Errorf("agentApp.Agent() = %v, want %v", got, rootAgent)
	}
	if got := agentApp.Node(); got != nil {
		t.Errorf("agentApp.Node() = %v, want nil", got)
	}
	if got := agentApp.Plugins(); got != nil {
		t.Errorf("agentApp.Plugins() = %v, want nil", got)
	}
	if got := agentApp.Compaction(); got != nil {
		t.Errorf("agentApp.Compaction() = %v, want nil", got)
	}
	if got := agentApp.ContextCache(); got != nil {
		t.Errorf("agentApp.ContextCache() = %v, want nil", got)
	}
	if got := agentApp.Resumable(); got != false {
		t.Errorf("agentApp.Resumable() = %t, want false", got)
	}

	rootNode := newTestNode("root_node")
	nodeApp, err := app.New(app.Config{
		Name:    "node_app",
		Node:    rootNode,
		Plugins: []*plugin.Plugin{},
	})
	if err != nil {
		t.Fatalf("New(node_app) error = %v", err)
	}
	if got := nodeApp.Name(); got != "node_app" {
		t.Errorf("nodeApp.Name() = %q, want %q", got, "node_app")
	}
	if got := nodeApp.Agent(); got != nil {
		t.Errorf("nodeApp.Agent() = %v, want nil", got)
	}
	if got := nodeApp.Node(); got != rootNode {
		t.Errorf("nodeApp.Node() = %v, want %v", got, rootNode)
	}
	if got := nodeApp.Plugins(); got != nil {
		t.Errorf("nodeApp.Plugins() = %v, want nil for empty input slice", got)
	}
	if got := nodeApp.Compaction(); got != nil {
		t.Errorf("nodeApp.Compaction() = %v, want nil", got)
	}
	if got := nodeApp.ContextCache(); got != nil {
		t.Errorf("nodeApp.ContextCache() = %v, want nil", got)
	}
	if got := nodeApp.Resumable(); got != false {
		t.Errorf("nodeApp.Resumable() = %t, want false", got)
	}

	for _, tc := range []struct {
		label string
		val   *app.App
	}{
		{label: "nil_pointer", val: nil},
		{label: "zero_value", val: &app.App{}},
	} {
		t.Run(tc.label, func(t *testing.T) {
			if got := tc.val.Name(); got != "" {
				t.Errorf("%s.Name() = %q, want \"\"", tc.label, got)
			}
			if got := tc.val.Agent(); got != nil {
				t.Errorf("%s.Agent() = %v, want nil", tc.label, got)
			}
			if got := tc.val.Node(); got != nil {
				t.Errorf("%s.Node() = %v, want nil", tc.label, got)
			}
			if got := tc.val.Plugins(); got != nil {
				t.Errorf("%s.Plugins() = %v, want nil", tc.label, got)
			}
			if got := tc.val.Compaction(); got != nil {
				t.Errorf("%s.Compaction() = %v, want nil", tc.label, got)
			}
			if got := tc.val.ContextCache(); got != nil {
				t.Errorf("%s.ContextCache() = %v, want nil", tc.label, got)
			}
			if got := tc.val.Resumable(); got != false {
				t.Errorf("%s.Resumable() = %t, want false", tc.label, got)
			}
		})
	}
}

func TestApp_DefensiveCopyAndConcurrentAccess(t *testing.T) {
	t.Parallel()

	rootAgent := newTestAgent(t, "root_agent")
	p1 := newTestPlugin(t, "p1")
	p2 := newTestPlugin(t, "p2")

	plugins := []*plugin.Plugin{p1}
	compCfg := &compaction.Config{CompactionInterval: 3, OverlapSize: 1}
	timeout := 5 * time.Second
	cacheCfg := &model.ContextCacheConfig{
		CacheIntervals: 15,
		TTL:            30 * time.Minute,
		MinTokens:      1024,
		CreateHTTPOptions: &genai.HTTPOptions{
			Headers:   http.Header{"X-Test": []string{"orig"}},
			ExtraBody: map[string]any{"nested": map[string]any{"k": "orig"}},
			Timeout:   &timeout,
			RetryOptions: &genai.HTTPRetryOptions{
				HTTPStatusCodes: []int32{429},
			},
		},
	}

	a, err := app.New(app.Config{
		Name:         "copy_app",
		Agent:        rootAgent,
		Plugins:      plugins,
		Compaction:   compCfg,
		ContextCache: cacheCfg,
		Resumable:    true,
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}

	// Mutate caller inputs after New returns.
	plugins[0] = p2
	compCfg.CompactionInterval = 99
	compCfg.OverlapSize = 88
	cacheCfg.CacheIntervals = 99
	cacheCfg.TTL = 99 * time.Minute
	cacheCfg.MinTokens = 9999
	cacheCfg.CreateHTTPOptions.Headers.Set("X-Test", "mutated")
	cacheCfg.CreateHTTPOptions.ExtraBody["nested"].(map[string]any)["k"] = "mutated"
	*cacheCfg.CreateHTTPOptions.Timeout = 99 * time.Second
	cacheCfg.CreateHTTPOptions.RetryOptions.HTTPStatusCodes[0] = 500

	// Mutate values returned by a first round of getter calls.
	firstPlugins := a.Plugins()
	if len(firstPlugins) != 1 {
		t.Fatalf("len(a.Plugins()) = %d, want 1", len(firstPlugins))
	}
	firstPlugins[0] = p2

	firstComp := a.Compaction()
	if firstComp == nil {
		t.Fatalf("a.Compaction() = nil, want non-nil")
	}
	firstComp.CompactionInterval = 77
	firstComp.OverlapSize = 66

	firstCache := a.ContextCache()
	if firstCache == nil || firstCache.CreateHTTPOptions == nil {
		t.Fatalf("a.ContextCache() = %v, want non-nil with CreateHTTPOptions", firstCache)
	}
	firstCache.CacheIntervals = 77
	firstCache.TTL = 77 * time.Minute
	firstCache.MinTokens = 7777
	firstCache.CreateHTTPOptions.Headers.Set("X-Test", "getter-mutated")
	firstCache.CreateHTTPOptions.ExtraBody["nested"].(map[string]any)["k"] = "getter-mutated"
	*firstCache.CreateHTTPOptions.Timeout = 77 * time.Second
	firstCache.CreateHTTPOptions.RetryOptions.HTTPStatusCodes[0] = 503

	// Concurrent reads and mutations of returned getter copies under -race.
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			if got := a.Name(); got != "copy_app" {
				t.Errorf("concurrent Name() = %q, want \"copy_app\"", got)
			}
			if got := a.Agent(); got != rootAgent {
				t.Errorf("concurrent Agent() = %v, want %v", got, rootAgent)
			}
			if got := a.Node(); got != nil {
				t.Errorf("concurrent Node() = %v, want nil", got)
			}
			if !a.Resumable() {
				t.Errorf("concurrent Resumable() = false, want true")
			}
			ps := a.Plugins()
			if len(ps) == 1 {
				ps[0] = p2
			}
			cc := a.Compaction()
			if cc != nil {
				cc.CompactionInterval = 11
			}
			cx := a.ContextCache()
			if cx != nil && cx.CreateHTTPOptions != nil {
				cx.CreateHTTPOptions.Headers.Set("X-Test", "goroutine")
				cx.CreateHTTPOptions.ExtraBody["nested"].(map[string]any)["k"] = "goroutine"
			}
		})
	}
	wg.Wait()

	// Verify second read sees original immutable values.
	gotPlugins := a.Plugins()
	if len(gotPlugins) != 1 || gotPlugins[0].Name() != "p1" {
		t.Fatalf("a.Plugins() = %v, want [p1]", gotPlugins)
	}
	gotComp := a.Compaction()
	if gotComp.CompactionInterval != 3 || gotComp.OverlapSize != 1 {
		t.Errorf("a.Compaction() = {%d, %d}, want {3, 1}", gotComp.CompactionInterval, gotComp.OverlapSize)
	}
	gotCache := a.ContextCache()
	if gotCache.CacheIntervals != 15 || gotCache.TTL != 30*time.Minute || gotCache.MinTokens != 1024 {
		t.Errorf("a.ContextCache() = {%d, %v, %d}, want {15, 30m, 1024}", gotCache.CacheIntervals, gotCache.TTL, gotCache.MinTokens)
	}
	if got := gotCache.CreateHTTPOptions.Headers.Get("X-Test"); got != "orig" {
		t.Errorf("Headers.Get(\"X-Test\") = %q, want \"orig\"", got)
	}
	if got := gotCache.CreateHTTPOptions.ExtraBody["nested"].(map[string]any)["k"]; got != "orig" {
		t.Errorf("ExtraBody nested k = %v, want \"orig\"", got)
	}
	if got := *gotCache.CreateHTTPOptions.Timeout; got != 5*time.Second {
		t.Errorf("Timeout = %v, want 5s", got)
	}
	if got := gotCache.CreateHTTPOptions.RetryOptions.HTTPStatusCodes; len(got) != 1 || got[0] != 429 {
		t.Errorf("RetryOptions.HTTPStatusCodes = %v, want [429]", got)
	}
	if !a.Resumable() {
		t.Errorf("a.Resumable() = false, want true")
	}
}

type typedNilStubAgent struct {
	agent.Agent
}

// funcNode, sliceNode and mapNode implement workflow.Node with non-pointer
// nilable kinds. Name reads the receiver, so it panics on a nil value.
type funcNode func() string

func (f funcNode) Name() string                                          { return f() }
func (funcNode) Description() string                                     { return "" }
func (funcNode) Config() workflow.NodeConfig                             { return workflow.NodeConfig{} }
func (funcNode) InputSchema() *jsonschema.Resolved                       { return nil }
func (funcNode) OutputSchema() *jsonschema.Resolved                      { return nil }
func (funcNode) ValidateInput(in any) (any, error)                       { return in, nil }
func (funcNode) ValidateOutput(out any) (any, error)                     { return out, nil }
func (funcNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] { return nil }

type sliceNode []string

func (s sliceNode) Name() string                                          { return s[0] }
func (sliceNode) Description() string                                     { return "" }
func (sliceNode) Config() workflow.NodeConfig                             { return workflow.NodeConfig{} }
func (sliceNode) InputSchema() *jsonschema.Resolved                       { return nil }
func (sliceNode) OutputSchema() *jsonschema.Resolved                      { return nil }
func (sliceNode) ValidateInput(in any) (any, error)                       { return in, nil }
func (sliceNode) ValidateOutput(out any) (any, error)                     { return out, nil }
func (sliceNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] { return nil }

type mapNode map[string]string

func (m mapNode) Name() string {
	name, ok := m["name"]
	if !ok {
		panic("mapNode has no name")
	}
	return name
}
func (mapNode) Description() string                                     { return "" }
func (mapNode) Config() workflow.NodeConfig                             { return workflow.NodeConfig{} }
func (mapNode) InputSchema() *jsonschema.Resolved                       { return nil }
func (mapNode) OutputSchema() *jsonschema.Resolved                      { return nil }
func (mapNode) ValidateInput(in any) (any, error)                       { return in, nil }
func (mapNode) ValidateOutput(out any) (any, error)                     { return out, nil }
func (mapNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] { return nil }

type chanNode chan string

func (chanNode) Name() string                                            { return "chan_node" }
func (chanNode) Description() string                                     { return "" }
func (chanNode) Config() workflow.NodeConfig                             { return workflow.NodeConfig{} }
func (chanNode) InputSchema() *jsonschema.Resolved                       { return nil }
func (chanNode) OutputSchema() *jsonschema.Resolved                      { return nil }
func (chanNode) ValidateInput(in any) (any, error)                       { return in, nil }
func (chanNode) ValidateOutput(out any) (any, error)                     { return out, nil }
func (chanNode) Run(agent.Context, any) iter.Seq2[*session.Event, error] { return nil }

func TestNew_RejectsTypedNilAgentOrNode(t *testing.T) {
	t.Parallel()

	validAgent := newTestAgent(t, "root_agent")
	validNode := newTestNode("root_node")

	var nilFnNode *workflow.FunctionNode
	var nilJoinNode *workflow.JoinNode
	var nilStubAgent *typedNilStubAgent

	tests := []struct {
		name    string
		cfg     app.Config
		wantErr string
	}{
		{
			name:    "typed_nil_function_node",
			cfg:     app.Config{Name: "my_app", Node: nilFnNode},
			wantErr: "invalid app configuration: root Agent or Node must be provided",
		},
		{
			name:    "typed_nil_join_node",
			cfg:     app.Config{Name: "my_app", Node: nilJoinNode},
			wantErr: "invalid app configuration: root Agent or Node must be provided",
		},
		{
			name:    "typed_nil_func_node",
			cfg:     app.Config{Name: "my_app", Node: funcNode(nil)},
			wantErr: "invalid app configuration: root Agent or Node must be provided",
		},
		{
			name:    "typed_nil_slice_node",
			cfg:     app.Config{Name: "my_app", Node: sliceNode(nil)},
			wantErr: "invalid app configuration: root Agent or Node must be provided",
		},
		{
			name:    "typed_nil_map_node",
			cfg:     app.Config{Name: "my_app", Node: mapNode(nil)},
			wantErr: "invalid app configuration: root Agent or Node must be provided",
		},
		{
			name:    "typed_nil_chan_node",
			cfg:     app.Config{Name: "my_app", Node: chanNode(nil)},
			wantErr: "invalid app configuration: root Agent or Node must be provided",
		},
		{
			name:    "typed_nil_agent",
			cfg:     app.Config{Name: "my_app", Agent: nilStubAgent},
			wantErr: "invalid app configuration: root Agent or Node must be provided",
		},
		{
			name:    "typed_nil_agent_and_typed_nil_node",
			cfg:     app.Config{Name: "my_app", Agent: nilStubAgent, Node: nilFnNode},
			wantErr: "invalid app configuration: root Agent or Node must be provided",
		},
		{
			name:    "valid_agent_with_typed_nil_node_rejected_as_both",
			cfg:     app.Config{Name: "my_app", Agent: validAgent, Node: nilFnNode},
			wantErr: "invalid app configuration: only one of Agent or Node may be provided",
		},
		{
			name:    "valid_node_with_typed_nil_agent_rejected_as_both",
			cfg:     app.Config{Name: "my_app", Agent: nilStubAgent, Node: validNode},
			wantErr: "invalid app configuration: only one of Agent or Node may be provided",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := app.New(tc.cfg)
			if got != nil {
				t.Errorf("New() = %v, want nil", got)
			}
			if !errors.Is(err, app.ErrInvalidApp) {
				t.Fatalf("New() error = %v, want error wrapping ErrInvalidApp", err)
			}
			if err.Error() != tc.wantErr {
				t.Errorf("New() error = %q, want %q", err.Error(), tc.wantErr)
			}
		})
	}

	// Non-pointer struct value implementing agent.Agent succeeds without reflect.Value.IsNil panic.
	valAg := typedNilStubAgent{Agent: validAgent}
	gotValApp, err := app.New(app.Config{Name: "val_app", Agent: valAg})
	if err != nil || gotValApp == nil || gotValApp.Name() != "val_app" {
		t.Fatalf("New(struct value Agent) = (%v, %v), want valid App", gotValApp, err)
	}
}
