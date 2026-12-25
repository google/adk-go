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
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/session"
)

func deleteMemory(t *testing.T, svc memory.Service, appName, userID, memoryID string) {
	t.Helper()
	if err := svc.DeleteMemory(t.Context(), &memory.DeleteRequest{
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

func TestDeleteMemory_ConcurrentWithSearchAndAdd(t *testing.T) {
	svc := memory.InMemoryService()
	addSession(t, svc, "s1", memoryTextEvent("e1", "alpha"))
	ctx := t.Context()

	var wg sync.WaitGroup
	for range 20 {
		wg.Go(func() {
			if err := svc.DeleteMemory(ctx, &memory.DeleteRequest{AppName: "app", UserID: "user", MemoryID: "e1"}); err != nil {
				t.Errorf("DeleteMemory() error = %v", err)
			}
		})
		wg.Go(func() {
			if _, err := svc.SearchMemory(ctx, &memory.SearchRequest{AppName: "app", UserID: "user", Query: "alpha"}); err != nil {
				t.Errorf("SearchMemory() error = %v", err)
			}
		})
		wg.Go(func() {
			if err := svc.AddEventsToMemory(ctx, &memory.AddEventsRequest{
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
