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

package database

import (
	"errors"
	"maps"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"gorm.io/gorm"

	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

var appendTS = time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

// createAt creates session sessionID of user "u1" in appName, stamped at
// when, with the initial state.
func createAt(t *testing.T, svc session.Service, appName, sessionID string, when time.Time, state map[string]any) session.Session {
	t.Helper()
	ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return when })
	resp, err := svc.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1", SessionID: sessionID, State: state})
	if err != nil {
		t.Fatalf("Create(%q, %q) error = %v", appName, sessionID, err)
	}
	return resp.Session
}

// getStored reads session sessionID of user "u1" back from svc, limited to
// the numRecent most recent events when numRecent is positive.
func getStored(t *testing.T, svc session.Service, appName, sessionID string, numRecent int) session.Session {
	t.Helper()
	resp, err := svc.Get(t.Context(), &session.GetRequest{AppName: appName, UserID: "u1", SessionID: sessionID, NumRecentEvents: numRecent})
	if err != nil {
		t.Fatalf("Get(%q, %q) error = %v", appName, sessionID, err)
	}
	return resp.Session
}

func eventIDs(s session.Session) []string {
	var ids []string
	for ev := range s.Events().All() {
		ids = append(ids, ev.ID)
	}
	return ids
}

func TestDatabaseService_Get_NegativeNumRecentEvents(t *testing.T) {
	ctx := t.Context()
	s := emptyService(t)
	sess := createAt(t, s, "app-omit-db", "s1", appendTS, map[string]any{"app:a": "av", "user:u": "uv", "sk": "sv"})
	for i, id := range []string{"e1", "e2"} {
		ev := &session.Event{ID: id, Author: "user", Timestamp: appendTS.Add(time.Duration(i+1) * time.Second)}
		if err := s.AppendEvent(ctx, sess, ev); err != nil {
			t.Fatalf("AppendEvent(%q) error = %v", id, err)
		}
	}
	eventsQueries := 0
	if err := s.db.Callback().Query().Before("gorm:query").Register("test:count_events", func(tx *gorm.DB) {
		if tx.Statement.Table == "events" {
			eventsQueries++
		}
	}); err != nil {
		t.Fatalf("register query callback: %v", err)
	}
	t.Cleanup(func() { _ = s.db.Callback().Query().Remove("test:count_events") })

	resp, err := s.Get(ctx, &session.GetRequest{AppName: "app-omit-db", UserID: "u1", SessionID: "s1", ExcludeEvents: true, NumRecentEvents: 1, After: appendTS.Add(time.Second)})
	if err != nil {
		t.Fatalf("Get(ExcludeEvents: true) error = %v", err)
	}
	if n := resp.Session.Events().Len(); n != 0 {
		t.Errorf("Get(ExcludeEvents: true) returned %d events, want 0", n)
	}
	if eventsQueries != 0 {
		t.Errorf("Get(ExcludeEvents: true) ran %d queries on events, want 0", eventsQueries)
	}
	if diff := cmp.Diff(map[string]any{"app:a": "av", "user:u": "uv", "sk": "sv"}, maps.Collect(resp.Session.State().All())); diff != "" {
		t.Errorf("Get(ExcludeEvents: true) state mismatch (-want +got):\n%s", diff)
	}
	if got := eventIDs(getStored(t, s, "app-omit-db", "s1", 0)); !cmp.Equal(got, []string{"e1", "e2"}) || eventsQueries != 1 {
		t.Errorf("Get() = events %v after %d queries on events; want [e1 e2] after 1", got, eventsQueries)
	}

	if _, err := s.Get(ctx, &session.GetRequest{AppName: "app-omit-db", UserID: "u1", SessionID: "missing", ExcludeEvents: true}); !errors.Is(err, session.ErrNotFound) {
		t.Errorf("Get(missing, ExcludeEvents: true) error = %v, want one wrapping session.ErrNotFound", err)
	}

	for _, exclude := range []bool{false, true} {
		_, err := s.Get(ctx, &session.GetRequest{AppName: "app-omit-db", UserID: "u1", SessionID: "s1", NumRecentEvents: -1, ExcludeEvents: exclude})
		if err == nil || err.Error() != "num_recent_events must not be negative, got -1" || errors.Is(err, session.ErrNotFound) {
			t.Errorf("Get(NumRecentEvents: -1, ExcludeEvents: %t) error = %v, want \"num_recent_events must not be negative, got -1\" not wrapping session.ErrNotFound", exclude, err)
		}
	}
}
