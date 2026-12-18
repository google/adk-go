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
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/adk/v2/plugin"
)

func TestPluginManagerClose(t *testing.T) {
	t.Run("nil manager and empty manager return nil", func(t *testing.T) {
		var nilPM *PluginManager
		if err := nilPM.Close(t.Context()); err != nil {
			t.Errorf("(*PluginManager)(nil).Close() = %v, want nil", err)
		}

		emptyPM, err := NewPluginManager(PluginConfig{})
		if err != nil {
			t.Fatalf("NewPluginManager() error = %v", err)
		}
		if err := emptyPM.Close(t.Context()); err != nil {
			t.Errorf("emptyPM.Close() = %v, want nil", err)
		}
	})

	t.Run("closes all plugins sequentially and joins errors", func(t *testing.T) {
		errFirst := errors.New("first failed")
		errThird := errors.New("third failed")

		var mu sync.Mutex
		var order []string

		p1, err := plugin.New(plugin.Config{
			Name: "p1",
			CloseFunc: func() error {
				mu.Lock()
				order = append(order, "p1")
				mu.Unlock()
				return errFirst
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p1) error = %v", err)
		}
		p2, err := plugin.New(plugin.Config{
			Name: "p2",
			CloseFunc: func() error {
				mu.Lock()
				order = append(order, "p2")
				mu.Unlock()
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p2) error = %v", err)
		}
		p3, err := plugin.New(plugin.Config{
			Name: "p3",
			CloseFunc: func() error {
				mu.Lock()
				order = append(order, "p3")
				mu.Unlock()
				return errThird
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p3) error = %v", err)
		}

		pm, err := NewPluginManager(PluginConfig{
			Plugins: []*plugin.Plugin{p1, p2, p3},
		})
		if err != nil {
			t.Fatalf("NewPluginManager() error = %v", err)
		}

		closeErr := pm.Close(t.Context())
		if !errors.Is(closeErr, errFirst) || !errors.Is(closeErr, errThird) {
			t.Fatalf("pm.Close() = %v, want both %v and %v", closeErr, errFirst, errThird)
		}
		if want := []string{"p1", "p2", "p3"}; !slices.Equal(order, want) {
			t.Errorf("close order = %v, want %v", order, want)
		}
	})

	t.Run("honors CloseTimeout and continues closing remaining plugins", func(t *testing.T) {
		unblock := make(chan struct{})
		defer close(unblock)

		var secondClosed atomic.Bool
		p1, err := plugin.New(plugin.Config{
			Name: "hanging",
			CloseFunc: func() error {
				<-unblock
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p1) error = %v", err)
		}
		p2, err := plugin.New(plugin.Config{
			Name: "healthy",
			CloseFunc: func() error {
				secondClosed.Store(true)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p2) error = %v", err)
		}

		pm, err := NewPluginManager(PluginConfig{
			Plugins:      []*plugin.Plugin{p1, p2},
			CloseTimeout: 25 * time.Millisecond,
		})
		if err != nil {
			t.Fatalf("NewPluginManager() error = %v", err)
		}

		closeErr := pm.Close(t.Context())
		if !errors.Is(closeErr, context.DeadlineExceeded) {
			t.Errorf("pm.Close() = %v, want context.DeadlineExceeded", closeErr)
		}
		if !secondClosed.Load() {
			t.Error("second plugin was not closed after first timed out")
		}
	})

	t.Run("respects caller context cancellation", func(t *testing.T) {
		var closeCalled atomic.Bool
		p, err := plugin.New(plugin.Config{
			Name: "fast",
			CloseFunc: func() error {
				closeCalled.Store(true)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New() error = %v", err)
		}

		pm, err := NewPluginManager(PluginConfig{
			Plugins:      []*plugin.Plugin{p},
			CloseTimeout: 5 * time.Second,
		})
		if err != nil {
			t.Fatalf("NewPluginManager() error = %v", err)
		}

		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		if closeErr := pm.Close(ctx); !errors.Is(closeErr, context.Canceled) {
			t.Errorf("pm.Close(canceled) = %v, want context.Canceled", closeErr)
		}
		// Give any spuriously spawned goroutine a chance to run before checking closeCalled.
		for range 20 {
			runtime.Gosched()
		}
		if closeCalled.Load() {
			t.Error("CloseFunc ran despite pre-canceled context")
		}
	})

	t.Run("uses default 30s timeout when CloseTimeout is non-positive", func(t *testing.T) {
		if defaultCloseTimeout != 30*time.Second {
			t.Errorf("defaultCloseTimeout = %v, want 30s", defaultCloseTimeout)
		}
		origDefault := defaultCloseTimeout
		defaultCloseTimeout = 25 * time.Millisecond
		t.Cleanup(func() { defaultCloseTimeout = origDefault })

		unblock := make(chan struct{})
		defer close(unblock)

		var fastClosed atomic.Bool
		pFast, err := plugin.New(plugin.Config{
			Name: "fast",
			CloseFunc: func() error {
				fastClosed.Store(true)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(fast) error = %v", err)
		}
		pSlow, err := plugin.New(plugin.Config{
			Name: "slow",
			CloseFunc: func() error {
				<-unblock
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(slow) error = %v", err)
		}

		if err := ClosePlugins(t.Context(), []*plugin.Plugin{pFast}, 0); err != nil {
			t.Errorf("ClosePlugins(fast, 0) = %v, want nil", err)
		}
		if !fastClosed.Load() {
			t.Error("fast plugin was not closed with CloseTimeout=0")
		}

		closeErr := ClosePlugins(t.Context(), []*plugin.Plugin{pSlow}, 0)
		if !errors.Is(closeErr, context.DeadlineExceeded) {
			t.Errorf("ClosePlugins(slow, 0) = %v, want context.DeadlineExceeded", closeErr)
		}
	})

	t.Run("recovers panic in CloseFunc and closes nil safely", func(t *testing.T) {
		pPanic, err := plugin.New(plugin.Config{
			Name:      "panicker",
			CloseFunc: func() error { panic("boom") },
		})
		if err != nil {
			t.Fatalf("plugin.New() error = %v", err)
		}
		var afterClosed atomic.Bool
		pAfter, err := plugin.New(plugin.Config{
			Name: "after",
			CloseFunc: func() error {
				afterClosed.Store(true)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New() error = %v", err)
		}

		closeErr := ClosePlugins(t.Context(), []*plugin.Plugin{nil, pPanic, pAfter}, time.Second)
		if closeErr == nil {
			t.Fatal("ClosePlugins() = nil, want error from panicking CloseFunc")
		}
		if got, want := closeErr.Error(), "error closing plugin 'panicker': panic of type string"; got != want {
			t.Errorf("ClosePlugins() error = %q, want %q", got, want)
		}
		if !afterClosed.Load() {
			t.Error("plugin after panicking plugin was not closed")
		}
	})

	t.Run("deduplicates identical plugin pointers", func(t *testing.T) {
		var p1Calls, p2Calls atomic.Int32
		p1, err := plugin.New(plugin.Config{
			Name: "p1",
			CloseFunc: func() error {
				p1Calls.Add(1)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p1) error = %v", err)
		}
		p2, err := plugin.New(plugin.Config{
			Name: "p2",
			CloseFunc: func() error {
				p2Calls.Add(1)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p2) error = %v", err)
		}

		if err := ClosePlugins(t.Context(), []*plugin.Plugin{p1, p2, p1, p2}, time.Second); err != nil {
			t.Fatalf("ClosePlugins() error = %v, want nil", err)
		}
		if got := p1Calls.Load(); got != 1 {
			t.Errorf("p1 close calls = %d, want 1", got)
		}
		if got := p2Calls.Load(); got != 1 {
			t.Errorf("p2 close calls = %d, want 1", got)
		}
	})

	t.Run("rejects nil context", func(t *testing.T) {
		//nolint:staticcheck // Intentionally testing nil context guard.
		if err := ClosePlugins(nil, nil, time.Second); err == nil {
			t.Fatal("ClosePlugins(nil, ...) = nil, want error")
		}
	})
}
