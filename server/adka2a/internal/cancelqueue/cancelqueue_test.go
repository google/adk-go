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

package cancelqueue_test

import (
	"context"
	"testing"

	"google.golang.org/adk/v2/server/adka2a/internal/cancelqueue"
)

type comparableQueue struct {
	id int
}

type nonComparableQueue struct {
	items []int
}

type interfaceWrappedQueue struct {
	inner any
}

func TestCancelQueue_Same(t *testing.T) {
	ptr1 := &comparableQueue{id: 1}
	ptr2 := &comparableQueue{id: 1}
	nonComp := nonComparableQueue{items: []int{1, 2}}
	wrappedNonComp := interfaceWrappedQueue{inner: nonComp}
	wrappedComp := interfaceWrappedQueue{inner: comparableQueue{id: 1}}

	t.Run("FromContext nil and absent", func(t *testing.T) {
		var nilCtx context.Context
		if q, ok := cancelqueue.FromContext(nilCtx); q != nil || ok {
			t.Fatalf("FromContext(nil) = (%v, %v), want (nil, false)", q, ok)
		}
		if q, ok := cancelqueue.FromContext(t.Context()); q != nil || ok {
			t.Fatalf("FromContext(empty) = (%v, %v), want (nil, false)", q, ok)
		}
	})

	t.Run("WithQueue round-trips non-nil and nil values", func(t *testing.T) {
		ctx := cancelqueue.WithQueue(t.Context(), ptr1)
		q, ok := cancelqueue.FromContext(ctx)
		if !ok || q != ptr1 {
			t.Fatalf("FromContext(WithQueue(ptr1)) = (%v, %v), want (%p, true)", q, ok, ptr1)
		}

		nilQueueCtx := cancelqueue.WithQueue(t.Context(), nil)
		q, ok = cancelqueue.FromContext(nilQueueCtx)
		if !ok || q != nil {
			t.Fatalf("FromContext(WithQueue(nil)) = (%v, %v), want (nil, true)", q, ok)
		}
	})

	tests := []struct {
		name    string
		execQ   any
		cancelQ any
		want    bool
	}{
		{
			name:    "identical pointers",
			execQ:   ptr1,
			cancelQ: ptr1,
			want:    true,
		},
		{
			name:    "distinct pointers to equal structs",
			execQ:   ptr1,
			cancelQ: ptr2,
			want:    false,
		},
		{
			name:    "identical comparable values",
			execQ:   comparableQueue{id: 7},
			cancelQ: comparableQueue{id: 7},
			want:    true,
		},
		{
			name:    "distinct comparable values",
			execQ:   comparableQueue{id: 7},
			cancelQ: comparableQueue{id: 8},
			want:    false,
		},
		{
			name:    "different dynamic types",
			execQ:   comparableQueue{id: 1},
			cancelQ: ptr1,
			want:    false,
		},
		{
			name:    "non-comparable struct values do not panic",
			execQ:   nonComp,
			cancelQ: nonComp,
			want:    false,
		},
		{
			name:    "interface-wrapping value struct holding non-comparable value does not panic",
			execQ:   wrappedNonComp,
			cancelQ: wrappedNonComp,
			want:    false,
		},
		{
			name:    "interface-wrapping value struct with one non-comparable side does not panic",
			execQ:   wrappedComp,
			cancelQ: wrappedNonComp,
			want:    false,
		},
		{
			name:    "interface-wrapping value struct holding equal comparable values",
			execQ:   wrappedComp,
			cancelQ: interfaceWrappedQueue{inner: comparableQueue{id: 1}},
			want:    true,
		},
		{
			name:    "both nil interfaces",
			execQ:   nil,
			cancelQ: nil,
			want:    false,
		},
		{
			name:    "exec nil interface",
			execQ:   nil,
			cancelQ: ptr1,
			want:    false,
		},
		{
			name:    "cancel nil interface",
			execQ:   ptr1,
			cancelQ: nil,
			want:    false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := cancelqueue.Same(tc.execQ, tc.cancelQ); got != tc.want {
				t.Fatalf("Same(%T, %T) = %v, want %v", tc.execQ, tc.cancelQ, got, tc.want)
			}
		})
	}
}
