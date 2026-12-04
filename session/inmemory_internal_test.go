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

package session

import (
	"fmt"
	"slices"
	"testing"
	"time"
)

// TestCompareByLastUpdate tests the comparator directly. List scans a map
// ordered by (app, user, session), so ties already arrive in tie-break order
// there and a test through List cannot tell whether the comparator breaks them.
func TestCompareByLastUpdate(t *testing.T) {
	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	mk := func(user, sessionID string, d time.Duration) Session {
		return &session{id: id{appName: "app", userID: user, sessionID: sessionID}, updatedAt: base.Add(d)}
	}
	// At time 0, u2/a ties with u1/a and u1/b. Its session ID sorts before
	// u1/b's but its user ID after, so only user ID then session ID gives the
	// want.
	sessions := []Session{
		mk("u2", "x", time.Minute),
		mk("u2", "a", 0),
		mk("u1", "b", 0),
		mk("u1", "c", time.Hour),
		mk("u1", "a", 0),
	}
	slices.SortStableFunc(sessions, compareByLastUpdate)
	var got []string
	for _, s := range sessions {
		got = append(got, s.UserID()+"/"+s.ID())
	}
	if want := []string{"u1/a", "u1/b", "u2/a", "u2/x", "u1/c"}; !slices.Equal(got, want) {
		t.Errorf("sorted with compareByLastUpdate = %v, want %v", got, want)
	}
}

// TestInMemoryGet_NumRecentEventsAllocatesOnlyReturnedEvents checks that Get
// with NumRecentEvents allocates room for only the events it returns.
func TestInMemoryGet_NumRecentEventsAllocatesOnlyReturnedEvents(t *testing.T) {
	ctx := t.Context()
	s := InMemoryService()
	created, err := s.Create(ctx, &CreateRequest{AppName: "app", UserID: "user", SessionID: "s"})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	base := time.Date(2026, time.January, 1, 0, 0, 0, 0, time.UTC)
	for i := range 100 {
		event := &Event{ID: fmt.Sprintf("e%d", i), Author: "agent", Timestamp: base.Add(time.Duration(i) * time.Minute)}
		if err := s.AppendEvent(ctx, created.Session, event); err != nil {
			t.Fatalf("AppendEvent(%d) error = %v", i, err)
		}
	}

	for _, after := range []time.Time{{}, base.Add(50 * time.Minute)} {
		got, err := s.Get(ctx, &GetRequest{AppName: "app", UserID: "user", SessionID: "s", NumRecentEvents: 5, After: after})
		if err != nil {
			t.Fatalf("Get(After: %v) error = %v", after, err)
		}
		evs := got.Session.(*session).events
		var ids []string
		for _, e := range evs {
			ids = append(ids, e.ID)
		}
		if want := []string{"e95", "e96", "e97", "e98", "e99"}; !slices.Equal(ids, want) {
			t.Errorf("Get(After: %v) event IDs = %v, want %v", after, ids, want)
		}
		if cap(evs) != 5 {
			t.Errorf("Get(After: %v) events capacity = %d, want 5", after, cap(evs))
		}
	}
}
