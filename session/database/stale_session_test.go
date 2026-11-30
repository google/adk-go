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
	"fmt"
	"sync"
	"testing"
	"time"

	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

var staleT0 = time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

// getSession reads session sessionID of user "u1" in appName from svc.
func getSession(t *testing.T, svc session.Service, appName, sessionID string) session.Session {
	t.Helper()
	resp, err := svc.Get(t.Context(), &session.GetRequest{AppName: appName, UserID: "u1", SessionID: sessionID})
	if err != nil {
		t.Fatalf("Get(%q, %q) error = %v", appName, sessionID, err)
	}
	return resp.Session
}

// An append through a session value that another writer has overtaken fails
// with an error that wraps session.ErrStaleSession and keeps its message, and
// stores nothing.
func TestDatabaseService_AppendEvent_StaleSessionWrapsErrStaleSession(t *testing.T) {
	svc := emptyService(t)
	ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return staleT0 })
	created, err := svc.Create(ctx, &session.CreateRequest{AppName: "app-stale", UserID: "u1", SessionID: "s1"})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	stale := getSession(t, svc, "app-stale", "s1")
	if err := svc.AppendEvent(t.Context(), created.Session, &session.Event{ID: "e1", Author: "user", Timestamp: staleT0.Add(time.Second)}); err != nil {
		t.Fatalf("AppendEvent(current) error = %v", err)
	}

	err = svc.AppendEvent(t.Context(), stale, &session.Event{ID: "e2", Author: "user", Timestamp: staleT0.Add(2 * time.Second)})

	if !errors.Is(err, session.ErrStaleSession) {
		t.Errorf("AppendEvent(stale) error = %v, want an error wrapping session.ErrStaleSession", err)
	}
	if got := getSession(t, svc, "app-stale", "s1").Events().Len(); got != 1 {
		t.Errorf("stored Events().Len() = %d, want 1", got)
	}
}

// Two appends through two values of one session that race each other end
// with one stored event and one error wrapping session.ErrStaleSession, on
// SQLite too, where the database itself does not lock the session row.
func TestDatabaseService_AppendEvent_ConcurrentStaleWriterGetsErrStaleSession(t *testing.T) {
	svc := emptyService(t)
	const appName = "app-concurrent"
	ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return staleT0 })
	if _, err := svc.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1", SessionID: "s1"}); err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	for i := range 8 {
		held := []session.Session{getSession(t, svc, appName, "s1"), getSession(t, svc, appName, "s1")}
		events := make([]*session.Event, 2)
		keys := make([]string, 2)
		for j := range 2 {
			keys[j] = fmt.Sprintf("sk%d-%d", i, j+1)
			events[j] = &session.Event{
				InvocationID: fmt.Sprintf("inv%d-%d", i, j+1),
				Author:       "user",
				Timestamp:    staleT0.Add(time.Duration(2*i+j+1) * time.Second),
				Actions:      session.EventActions{StateDelta: map[string]any{keys[j]: fmt.Sprintf("v%d-%d", i, j+1)}},
			}
		}

		errs := make([]error, 2)
		var wg sync.WaitGroup
		for j := range 2 {
			wg.Go(func() { errs[j] = svc.AppendEvent(t.Context(), held[j], events[j]) })
		}
		wg.Wait()

		var winner, loser int
		switch {
		case errs[0] == nil && errors.Is(errs[1], session.ErrStaleSession):
			winner, loser = 0, 1
		case errs[1] == nil && errors.Is(errs[0], session.ErrStaleSession):
			winner, loser = 1, 0
		default:
			t.Fatalf("iteration %d: AppendEvent errors = [%v, %v], want one nil and one ErrStaleSession", i, errs[0], errs[1])
		}
		if got := held[loser].Events().Len(); got != i {
			t.Errorf("iteration %d: losing value Events().Len() = %d, want %d", i, got, i)
		}
		stored := getSession(t, svc, appName, "s1")
		if got := stored.Events().Len(); got != i+1 {
			t.Errorf("iteration %d: stored Events().Len() = %d, want %d", i, got, i+1)
		}
		if _, err := stored.State().Get(keys[winner]); err != nil {
			t.Errorf("iteration %d: stored State().Get(%q) error = %v, want the winner's key", i, keys[winner], err)
		}
		if _, err := stored.State().Get(keys[loser]); !errors.Is(err, session.ErrStateKeyNotExist) {
			t.Errorf("iteration %d: stored State().Get(%q) error = %v, want ErrStateKeyNotExist", i, keys[loser], err)
		}
	}
}
