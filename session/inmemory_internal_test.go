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

// TestInMemoryService_CreateStateScopes checks that Create splits app:, user:,
// and session-local state the same way AppendEvent does: only non-prefixed,
// non-temp keys are stored on the session, and temp: keys are dropped.
func TestInMemoryService_CreateStateScopes(t *testing.T) {
	ctx := t.Context()
	svc := InMemoryService()
	s := svc.(*inMemoryService)

	resp, err := s.Create(ctx, &CreateRequest{
		AppName:   "app",
		UserID:    "user",
		SessionID: "s",
		State: map[string]any{
			"temp:t": "tmp",
			"app:a":  "app-value",
			"user:u": "user-value",
			"local":  "session-value",
		},
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	wantMerged := map[string]any{
		"app:a":  "app-value",
		"user:u": "user-value",
		"local":  "session-value",
	}
	collect := func(st State) map[string]any {
		got := make(map[string]any)
		for k, v := range st.All() {
			got[k] = v
		}
		return got
	}
	checkMerged := func(name string, st State) {
		t.Helper()
		got := collect(st)
		if len(got) != len(wantMerged) {
			t.Errorf("%s state = %v, want %v", name, got, wantMerged)
			return
		}
		for k, want := range wantMerged {
			if got[k] != want {
				t.Errorf("%s state[%q] = %v, want %v", name, k, got[k], want)
			}
		}
	}
	checkMerged("Create", resp.Session.State())

	got, err := s.Get(ctx, &GetRequest{AppName: "app", UserID: "user", SessionID: "s"})
	if err != nil {
		t.Fatalf("Get() error = %v", err)
	}
	checkMerged("Get", got.Session.State())

	list, err := s.List(ctx, &ListRequest{AppName: "app", UserID: "user"})
	if err != nil {
		t.Fatalf("List() error = %v", err)
	}
	if len(list.Sessions) != 1 {
		t.Fatalf("List() returned %d sessions, want 1", len(list.Sessions))
	}
	checkMerged("List", list.Sessions[0].State())

	stored, ok := s.sessions.Get(id{appName: "app", userID: "user", sessionID: "s"}.Encode())
	if !ok {
		t.Fatal("session not stored")
	}
	if len(stored.state) != 1 || stored.state["local"] != "session-value" {
		t.Errorf("stored session state = %v, want only local session key", stored.state)
	}
	if got := s.appState["app"]["a"]; got != "app-value" {
		t.Errorf("stored app state[\"a\"] = %v, want %q", got, "app-value")
	}
	if got := s.userState["app"]["user"]["u"]; got != "user-value" {
		t.Errorf("stored user state[\"u\"] = %v, want %q", got, "user-value")
	}
}
