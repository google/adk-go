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

package runconfig

import "sync"

// invocationStore is a map of values owned by one invocation and shared
// across every agent call within that invocation.
type invocationStore struct {
	mu     sync.Mutex
	values map[any]any
}

// InvocationValue returns the value stored under key for this invocation, and
// whether there is one. A nil receiver, the RunConfig of a context the runner
// did not build, holds nothing.
func (c *RunConfig) InvocationValue(key any) (any, bool) {
	if c == nil {
		return nil, false
	}
	c.store.mu.Lock()
	defer c.store.mu.Unlock()
	v, ok := c.store.values[key]
	return v, ok
}

// LoadOrStoreInvocationValue returns the value stored under key for this
// invocation and true when there is one. Otherwise it stores v and returns v
// and false. The two steps are atomic, so concurrent callers all get the one
// value that was stored. A nil receiver keeps nothing and returns v and false,
// so a caller on a context without a RunConfig uses v for that one call.
//
// key must be comparable; callers use unexported struct types so that keys of
// different packages cannot collide.
func (c *RunConfig) LoadOrStoreInvocationValue(key, v any) (actual any, loaded bool) {
	if c == nil {
		return v, false
	}
	c.store.mu.Lock()
	defer c.store.mu.Unlock()
	if old, ok := c.store.values[key]; ok {
		return old, true
	}
	if c.store.values == nil {
		c.store.values = make(map[any]any)
	}
	c.store.values[key] = v
	return v, false
}
