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
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/plugininternal/plugincontext"
	"google.golang.org/adk/v2/plugin"
)

func TestPluginManager_HasPlugins(t *testing.T) {
	p, err := plugin.New(plugin.Config{Name: "test-plugin"})
	if err != nil {
		t.Fatalf("plugin.New() error = %v", err)
	}
	withPlugin, err := NewPluginManager(PluginConfig{Plugins: []*plugin.Plugin{p}})
	if err != nil {
		t.Fatalf("NewPluginManager() error = %v", err)
	}
	empty, err := NewPluginManager(PluginConfig{})
	if err != nil {
		t.Fatalf("NewPluginManager() error = %v", err)
	}

	tests := []struct {
		name string
		pm   *PluginManager
		want bool
	}{
		{name: "nil manager", pm: nil, want: false},
		{name: "empty manager", pm: empty, want: false},
		{name: "manager with a plugin", pm: withPlugin, want: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.pm.HasPlugins(); got != tt.want {
				t.Errorf("HasPlugins() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestFromContext(t *testing.T) {
	pm, err := NewPluginManager(PluginConfig{})
	if err != nil {
		t.Fatalf("NewPluginManager() error = %v", err)
	}
	if got := FromContext(ToContext(context.Background(), pm)); got != pm {
		t.Errorf("FromContext() did not return the manager stored by ToContext")
	}
	if got := FromContext(context.Background()); got != nil {
		t.Errorf("FromContext() on an empty context = non-nil, want nil")
	}
	if got := plugin.FromContext(ToContext(context.Background(), nil)); got != nil {
		t.Errorf("plugin.FromContext(ToContext(ctx, nil)) = %v, want nil", got)
	}
	nonListerCtx := context.WithValue(context.Background(), plugincontext.PluginManagerCtxKey, struct{}{})
	if got := plugin.FromContext(nonListerCtx); got != nil {
		t.Errorf("plugin.FromContext(non-lister value) = %v, want nil", got)
	}
}

func TestTakeInheritedPlugins(t *testing.T) {
	p, err := plugin.New(plugin.Config{Name: "test-plugin"})
	if err != nil {
		t.Fatalf("plugin.New() error = %v", err)
	}
	pm, err := NewPluginManager(PluginConfig{Plugins: []*plugin.Plugin{p}})
	if err != nil {
		t.Fatalf("NewPluginManager() error = %v", err)
	}
	ctx := ToContext(context.Background(), pm)

	if _, got := TakeInheritedPlugins(ctx); got != nil {
		t.Errorf("TakeInheritedPlugins() without a mark = non-nil, want nil")
	}
	cleared, got := TakeInheritedPlugins(WithInheritedPlugins(ctx))
	if got != pm {
		t.Errorf("TakeInheritedPlugins() did not return the marked manager")
	}
	if _, again := TakeInheritedPlugins(cleared); again != nil {
		t.Errorf("TakeInheritedPlugins() on a cleared context = non-nil, want nil")
	}
}

func TestPluginManager_Plugins(t *testing.T) {
	p1, err := plugin.New(plugin.Config{Name: "p1"})
	if err != nil {
		t.Fatalf("plugin.New(p1) error = %v", err)
	}
	p2, err := plugin.New(plugin.Config{Name: "p2"})
	if err != nil {
		t.Fatalf("plugin.New(p2) error = %v", err)
	}
	withPlugins, err := NewPluginManager(PluginConfig{Plugins: []*plugin.Plugin{p1, p2}})
	if err != nil {
		t.Fatalf("NewPluginManager() error = %v", err)
	}
	empty, err := NewPluginManager(PluginConfig{})
	if err != nil {
		t.Fatalf("NewPluginManager() error = %v", err)
	}

	tests := []struct {
		name string
		pm   *PluginManager
		want []*plugin.Plugin
	}{
		{name: "nil manager", pm: nil, want: nil},
		{name: "empty manager", pm: empty, want: nil},
		{name: "registered plugins in order", pm: withPlugins, want: []*plugin.Plugin{p1, p2}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.pm.Plugins()
			if tt.want == nil {
				if got != nil {
					t.Fatalf("Plugins() = %v, want nil", got)
				}
				return
			}
			if len(got) != len(tt.want) {
				t.Fatalf("len(Plugins()) = %d, want %d", len(got), len(tt.want))
			}
			for i := range tt.want {
				if got[i] != tt.want[i] {
					t.Errorf("Plugins()[%d] = %p, want %p", i, got[i], tt.want[i])
				}
			}
		})
	}

	t.Run("defensive copy", func(t *testing.T) {
		got := withPlugins.Plugins()
		got[0] = nil
		again := withPlugins.Plugins()
		if len(again) != 2 || again[0] != p1 || again[1] != p2 {
			t.Fatalf("mutating returned slice affected manager: got %v", again)
		}
	})
}

func TestPluginManager_RunAfterRunCallback(t *testing.T) {
	runErr := errors.New("run failed")
	errA := errors.New("a failed")
	errB := errors.New("b failed")

	tests := []struct {
		name         string
		runErr       error
		errs         []error // returned by each plugin's AfterRunCallback
		wantAfterRun bool
		wantReturned []error // errors the returned error must wrap; nil for nil
		wantNotified []error // errors OnRunErrorCallback's error must wrap; nil for no call
	}{
		{name: "success", errs: []error{nil, nil}, wantAfterRun: true},
		{name: "failed run skips after run", runErr: runErr, errs: []error{errA, errB}, wantNotified: []error{runErr}},
		{name: "one plugin fails", errs: []error{errA, nil}, wantAfterRun: true, wantReturned: []error{errA}, wantNotified: []error{errA}},
		{name: "every plugin fails", errs: []error{errA, errB}, wantAfterRun: true, wantReturned: []error{errA, errB}, wantNotified: []error{errA, errB}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			afterRuns := 0
			var notified [][]error // OnRunErrorCallback errors, per plugin
			var plugins []*plugin.Plugin
			for i, retErr := range tt.errs {
				notified = append(notified, nil)
				p, err := plugin.New(plugin.Config{
					Name: string(rune('a' + i)),
					AfterRunCallback: func(agent.InvocationContext) error {
						afterRuns++
						return retErr
					},
					OnRunErrorCallback: func(_ agent.InvocationContext, err error) {
						notified[i] = append(notified[i], err)
					},
				})
				if err != nil {
					t.Fatal(err)
				}
				plugins = append(plugins, p)
			}
			pm, err := NewPluginManager(PluginConfig{Plugins: plugins})
			if err != nil {
				t.Fatal(err)
			}

			got := pm.RunAfterRunCallback(nil, tt.runErr)

			wantAfterRuns := 0
			if tt.wantAfterRun {
				wantAfterRuns = len(tt.errs)
			}
			if afterRuns != wantAfterRuns {
				t.Errorf("AfterRunCallback calls = %d, want %d", afterRuns, wantAfterRuns)
			}
			// A failed run's error reaches OnRunErrorCallback as is, so a plugin
			// can match it by identity.
			if tt.runErr != nil {
				for i, n := range notified {
					if len(n) == 1 && n[0] != tt.runErr {
						t.Errorf("plugin %d OnRunErrorCallback error = %#v, want the run error itself", i, n[0])
					}
				}
			}
			if (got == nil) != (tt.wantReturned == nil) {
				t.Fatalf("RunAfterRunCallback() = %v, want error: %v", got, tt.wantReturned != nil)
			}
			for _, want := range tt.wantReturned {
				if !errors.Is(got, want) {
					t.Errorf("RunAfterRunCallback() = %v, want it to wrap %v", got, want)
				}
			}
			for i, n := range notified {
				if tt.wantNotified == nil {
					if len(n) != 0 {
						t.Errorf("plugin %d OnRunErrorCallback calls = %v, want none", i, n)
					}
					continue
				}
				if len(n) != 1 {
					t.Errorf("plugin %d OnRunErrorCallback calls = %v, want 1", i, n)
					continue
				}
				for _, want := range tt.wantNotified {
					if !errors.Is(n[0], want) {
						t.Errorf("plugin %d OnRunErrorCallback error = %v, want it to wrap %v", i, n[0], want)
					}
				}
			}
		})
	}
}
