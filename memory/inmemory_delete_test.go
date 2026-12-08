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

package memory_test

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/session"
)

func deleteMemory(t *testing.T, svc memory.Service, appName, userID, memoryID string) {
	t.Helper()
	if err := memory.DeleteMemory(t.Context(), svc, &memory.DeleteRequest{
		AppName: appName, UserID: userID, MemoryID: memoryID,
	}); err != nil {
		t.Fatalf("DeleteMemory(%q) error = %v", memoryID, err)
	}
}

func TestDeleteMemory_RemovesEntryAndKeepsItOut(t *testing.T) {
	svc := memory.InMemoryService()
	e1 := memoryTextEvent("e1", "alpha one")
	e2 := memoryTextEvent("e2", "alpha two")
	addSession(t, svc, "s1", e1, e2)
	addEvents(t, svc, "s2", memoryTextEvent("e1", "alpha copy"))

	deleteMemory(t, svc, "app", "user", "e1")

	if diff := cmp.Diff([]string{"e2"}, memoryIDs(search(t, svc, "alpha"))); diff != "" {
		t.Errorf("after delete, IDs mismatch (-want +got):\n%s", diff)
	}

	addSession(t, svc, "s1", e1, e2, memoryTextEvent("e3", "alpha three"))
	addEvents(t, svc, "s2", e1)
	addEvents(t, svc, "", e1)

	if diff := cmp.Diff([]string{"e2", "e3"}, memoryIDs(search(t, svc, "alpha"))); diff != "" {
		t.Errorf("after re-ingest, IDs mismatch (-want +got):\n%s", diff)
	}
}

func TestDeleteMemory_ScopedToAppAndUser(t *testing.T) {
	svc := memory.InMemoryService()
	addEvents(t, svc, "s1", memoryTextEvent("e1", "alpha"))

	deleteMemory(t, svc, "app", "other-user", "e1")
	deleteMemory(t, svc, "other-app", "user", "e1")

	if diff := cmp.Diff([]string{"e1"}, memoryIDs(search(t, svc, "alpha"))); diff != "" {
		t.Errorf("IDs mismatch (-want +got):\n%s", diff)
	}
}

func TestDeleteMemory_NoMatchIsNoop(t *testing.T) {
	svc := memory.InMemoryService()

	deleteMemory(t, svc, "app", "user", "e1")
	addEvents(t, svc, "s1", memoryTextEvent("e1", "alpha"), memoryTextEvent("", "alpha blank"))
	deleteMemory(t, svc, "app", "user", "e2")
	deleteMemory(t, svc, "app", "user", "")
	addEvents(t, svc, "s1", memoryTextEvent("e2", "alpha later"))

	// A delete before the ID was stored must not block it.
	if diff := cmp.Diff([]string{"e1", "", "e2"}, memoryIDs(search(t, svc, "alpha"))); diff != "" {
		t.Errorf("IDs mismatch (-want +got):\n%s", diff)
	}
}

type acceptingDeleter struct{ eventlessService }

func (acceptingDeleter) DeleteMemory(context.Context, *memory.DeleteRequest) error { return nil }

func TestDeleteMemory_Errors(t *testing.T) {
	err := memory.DeleteMemory(t.Context(), eventlessService{}, &memory.DeleteRequest{MemoryID: "e1"})
	if !errors.Is(err, memory.ErrDeleteUnsupported) || !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("DeleteMemory() unsupported error = %v, want ErrDeleteUnsupported wrapping errors.ErrUnsupported", err)
	}

	for _, tt := range []struct {
		name    string
		call    func(ctx context.Context) error
		wantErr string
	}{
		{
			name: "nil service",
			call: func(ctx context.Context) error {
				return memory.DeleteMemory(ctx, nil, &memory.DeleteRequest{})
			},
			wantErr: "memory: service must not be nil",
		},
		{
			name: "nil request to a Deleter that accepts it",
			call: func(ctx context.Context) error {
				return memory.DeleteMemory(ctx, acceptingDeleter{}, nil)
			},
			wantErr: "memory: DeleteRequest must not be nil",
		},
		{
			name: "Deleter nil request",
			call: func(ctx context.Context) error {
				return memory.InMemoryService().(memory.Deleter).DeleteMemory(ctx, nil)
			},
			wantErr: "memory: DeleteRequest must not be nil",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.call(t.Context())
			if err == nil || err.Error() != tt.wantErr {
				t.Errorf("error = %v, want %q", err, tt.wantErr)
			}
		})
	}
}

func TestDeleteMemory_ConcurrentWithSearchAndAdd(t *testing.T) {
	svc := memory.InMemoryService()
	addSession(t, svc, "s1", memoryTextEvent("e1", "alpha"))
	ctx := t.Context()

	var wg sync.WaitGroup
	for range 20 {
		wg.Go(func() {
			if err := memory.DeleteMemory(ctx, svc, &memory.DeleteRequest{AppName: "app", UserID: "user", MemoryID: "e1"}); err != nil {
				t.Errorf("DeleteMemory() error = %v", err)
			}
		})
		wg.Go(func() {
			if _, err := svc.SearchMemory(ctx, &memory.SearchRequest{AppName: "app", UserID: "user", Query: "alpha"}); err != nil {
				t.Errorf("SearchMemory() error = %v", err)
			}
		})
		wg.Go(func() {
			if err := memory.AddEventsToMemory(ctx, svc, &memory.AddEventsRequest{
				AppName: "app", UserID: "user", SessionID: "s2", Events: []*session.Event{memoryTextEvent("e1", "alpha")},
			}); err != nil {
				t.Errorf("AddEventsToMemory() error = %v", err)
			}
		})
	}
	wg.Wait()

	// Whatever the interleaving, one more delete leaves e1 out for good.
	deleteMemory(t, svc, "app", "user", "e1")
	addEvents(t, svc, "s2", memoryTextEvent("e1", "alpha"))
	if got := memoryIDs(search(t, svc, "alpha")); len(got) != 0 {
		t.Errorf("IDs = %v, want none", got)
	}
}
