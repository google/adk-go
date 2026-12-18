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

package runner_test

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
)

func TestPluginConfigClose(t *testing.T) {
	t.Run("empty config returns nil", func(t *testing.T) {
		if err := (runner.PluginConfig{}).Close(t.Context()); err != nil {
			t.Errorf("PluginConfig{}.Close() = %v, want nil", err)
		}
	})

	t.Run("closes plugins and honors CloseTimeout", func(t *testing.T) {
		unblock := make(chan struct{})
		defer close(unblock)

		var secondClosed atomic.Bool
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
		pFast, err := plugin.New(plugin.Config{
			Name: "fast",
			CloseFunc: func() error {
				secondClosed.Store(true)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(fast) error = %v", err)
		}

		cfg := runner.PluginConfig{
			Plugins:      []*plugin.Plugin{nil, pSlow, pFast},
			CloseTimeout: 25 * time.Millisecond,
		}
		err = cfg.Close(t.Context())
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("cfg.Close() = %v, want context.DeadlineExceeded", err)
		}
		if !secondClosed.Load() {
			t.Error("fast plugin was not closed after slow plugin timed out")
		}
	})
}
