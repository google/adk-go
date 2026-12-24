// Copyright 2025 Google LLC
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

package vertexai

import (
	"fmt"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"

	"google.golang.org/adk/v2/session"
)

func TestLocalSessionEventsSnapshot(t *testing.T) {
	first := &session.Event{ID: "first"}
	s := &localSession{events: []*session.Event{first}}
	snapshot := s.Events()

	// Replacing a slot must not change a previously returned history snapshot.
	s.mu.Lock()
	s.events[0] = &session.Event{ID: "replacement"}
	s.mu.Unlock()
	if err := s.appendEvent(&session.Event{ID: "second"}); err != nil {
		t.Fatal(err)
	}
	if got := snapshot.Len(); got != 1 {
		t.Fatalf("snapshot.Len() = %d, want 1", got)
	}
	if got := snapshot.At(0); got != first {
		t.Errorf("snapshot.At(0) = %v, want original event %v", got, first)
	}
	for event := range snapshot.All() {
		if event != first {
			t.Errorf("snapshot.All() yielded %v, want original event %v", event, first)
		}
	}
}

func TestLocalSessionEventsConcurrentAppend(t *testing.T) {
	t.Parallel()
	const count = 250
	s := &localSession{}
	start := make(chan struct{})
	var wg sync.WaitGroup
	wg.Go(func() {
		<-start
		for i := range count {
			if err := s.appendEvent(&session.Event{ID: fmt.Sprint(i)}); err != nil {
				t.Errorf("appendEvent: %v", err)
				return
			}
			runtime.Gosched()
		}
	})
	close(start)
	for range count {
		snapshot := s.Events()
		n := 0
		for event := range snapshot.All() {
			if event == nil || event.ID != fmt.Sprint(n) {
				t.Errorf("snapshot event %d = %v, want ID %q", n, event, fmt.Sprint(n))
				break
			}
			n++
		}
		if n != snapshot.Len() {
			t.Errorf("snapshot iteration count = %d, want %d", n, snapshot.Len())
		}
		runtime.Gosched()
	}
	wg.Wait()
	if got := s.Events().Len(); got != count {
		t.Errorf("final event count = %d, want %d", got, count)
	}
}

func TestSortSessionsByLastUpdate(t *testing.T) {
	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	mk := func(user, id string, d time.Duration) session.Session {
		return &localSession{userID: user, sessionID: id, updatedAt: base.Add(d)}
	}
	// At time 0, u2/a ties with u1/a and u1/b. Its session ID sorts before
	// u1/b's but its user ID after, so only user ID then session ID gives the
	// want.
	sessions := []session.Session{
		mk("u2", "x", time.Minute),
		mk("u2", "a", 0),
		mk("u1", "b", 0),
		mk("u1", "c", time.Hour),
		mk("u1", "a", 0),
	}
	sortSessionsByLastUpdate(sessions)
	var got []string
	for _, s := range sessions {
		got = append(got, s.UserID()+"/"+s.ID())
	}
	if want := []string{"u1/a", "u1/b", "u2/a", "u2/x", "u1/c"}; !slices.Equal(got, want) {
		t.Errorf("sortSessionsByLastUpdate() = %v, want %v", got, want)
	}
}

func TestLocalSessionStateSetOnNilMap(t *testing.T) {
	s := &localSession{appName: "app", userID: "user", sessionID: "s1"}

	if err := s.State().Set("k", "v"); err != nil {
		t.Fatalf("State().Set() error = %v", err)
	}
	got, err := s.State().Get("k")
	if err != nil {
		t.Fatalf("State().Get() error = %v", err)
	}
	if got != "v" {
		t.Errorf("State().Get(\"k\") = %v, want %q", got, "v")
	}
}
