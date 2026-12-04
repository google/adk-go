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

// Package cancelqueue carries an opaque target-queue identity in context so
// the v2 A2A executor can determine whether a cancel call targets the same
// queue as an active execution without importing a2a-go v0.3 types.
package cancelqueue

import (
	"context"
	"reflect"
)

type queueKey struct{}

type queueHolder struct {
	queue any
}

// WithQueue returns a copy of ctx carrying q as the target queue identity.
func WithQueue(ctx context.Context, q any) context.Context {
	return context.WithValue(ctx, queueKey{}, queueHolder{queue: q})
}

// FromContext returns the target queue identity stored in ctx by [WithQueue].
// It returns (nil, false) when ctx is nil or carries no queue identity.
func FromContext(ctx context.Context) (any, bool) {
	if ctx == nil {
		return nil, false
	}
	holder, ok := ctx.Value(queueKey{}).(queueHolder)
	if !ok {
		return nil, false
	}
	return holder.queue, true
}

// Same reports whether execQ and cancelQ refer to the same non-nil, comparable
// queue value. Nil interfaces and non-comparable values return false without
// panicking.
func Same(execQ, cancelQ any) bool {
	if execQ == nil || cancelQ == nil {
		return false
	}
	ve := reflect.ValueOf(execQ)
	vc := reflect.ValueOf(cancelQ)
	if ve.Type() != vc.Type() || !ve.Comparable() || !vc.Comparable() {
		return false
	}
	return execQ == cancelQ
}
