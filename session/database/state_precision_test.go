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
	"encoding/json"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/session"
)

// storedStateExceedingFloat64Precision is state as adk-python or another exact
// writer stores it: integers above 2^53, nested and negative ones included,
// which a float64 cannot hold exactly.
const storedStateExceedingFloat64Precision = `{"big":9007199254740993,"neg":-9007199254740993,"nested":{"n":1152921504606846977,"list":[9007199254740995,0.1]},"ratio":0.1}`

// seedStoredState replaces the state column of one row with raw JSON, standing
// in for a writer that stores integers exactly.
func seedStoredState(t *testing.T, s *databaseService, table, where string, args ...any) {
	t.Helper()
	if err := s.db.Exec("UPDATE "+table+" SET state = ? WHERE "+where, append([]any{storedStateExceedingFloat64Precision}, args...)...).Error; err != nil {
		t.Fatalf("seeding %s state: %v", table, err)
	}
}

func readStoredState(t *testing.T, s *databaseService, query string, args ...any) string {
	t.Helper()
	var state string
	if err := s.db.Raw(query, args...).Scan(&state).Error; err != nil {
		t.Fatalf("reading stored state: %v", err)
	}
	return state
}

// checkStoredState compares stored JSON with want, ignoring key order.
func checkStoredState(t *testing.T, label, got, want string) {
	t.Helper()
	decode := func(s string) map[string]any {
		var m exactStateMap
		if err := m.Scan(s); err != nil {
			t.Fatalf("%s: stored state %s is not a JSON object: %v", label, s, err)
		}
		return stateMap(m)
	}
	if diff := cmp.Diff(decode(want), decode(got)); diff != "" {
		t.Errorf("%s: stored state = %s, want %s (-want +got):\n%s", label, got, want, diff)
	}
}

func appendStateDelta(t *testing.T, s *databaseService, sessionID string, delta map[string]any) {
	t.Helper()
	ctx := t.Context()
	got, err := s.Get(ctx, &session.GetRequest{AppName: "app", UserID: "user", SessionID: sessionID})
	if err != nil {
		t.Fatalf("Get() error = %v", err)
	}
	ev := session.NewEvent(ctx, "inv")
	ev.Author = "agent"
	ev.Timestamp = time.Now()
	ev.Actions.StateDelta = delta
	if err := s.AppendEvent(ctx, got.Session, ev); err != nil {
		t.Fatalf("AppendEvent(%v) error = %v", delta, err)
	}
}

func TestDatabaseService_AppendEvent_KeepsUntouchedSessionStateExact(t *testing.T) {
	// Appending an event saves the session row again. The rewrite must not
	// round an integer above 2^53 that the event does not touch.
	ctx := t.Context()
	const query = "SELECT state FROM sessions WHERE id = ?"

	for _, tc := range []struct {
		name  string
		delta map[string]any
		want  string
	}{
		{
			name:  "unrelated session delta",
			delta: map[string]any{"other": 1},
			want:  storedStateExceedingFloat64Precision[:len(storedStateExceedingFloat64Precision)-1] + `,"other":1}`,
		},
		{
			name:  "no persisted delta",
			delta: map[string]any{"temp:scratch": 1},
			want:  storedStateExceedingFloat64Precision,
		},
		{
			name:  "delta replaces one large integer",
			delta: map[string]any{"big": int64(1<<53 + 3)},
			want:  `{"big":9007199254740995,"neg":-9007199254740993,"nested":{"n":1152921504606846977,"list":[9007199254740995,0.1]},"ratio":0.1}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := emptyService(t)
			created, err := s.Create(ctx, &session.CreateRequest{
				AppName: "app", UserID: "user",
				State: map[string]any{"big": int64(1<<53 + 1)},
			})
			if err != nil {
				t.Fatalf("Create() error = %v", err)
			}
			id := created.Session.ID()
			seedStoredState(t, s, "sessions", "id = ?", id)
			if got := readStoredState(t, s, query, id); got != storedStateExceedingFloat64Precision {
				t.Fatalf("seeded state = %s, want %s", got, storedStateExceedingFloat64Precision)
			}

			appendStateDelta(t, s, id, tc.delta)
			checkStoredState(t, tc.name, readStoredState(t, s, query, id), tc.want)
		})
	}
}

func TestDatabaseService_AppendEvent_KeepsUntouchedSharedStateExact(t *testing.T) {
	// An app or user state delta rewrites the whole shared row, which must
	// keep integers above 2^53 in keys the event does not touch.
	ctx := t.Context()
	s := emptyService(t)
	created, err := s.Create(ctx, &session.CreateRequest{
		AppName: "app", UserID: "user",
		State: map[string]any{"app:seed": 1, "user:seed": 1},
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	seedStoredState(t, s, "app_states", "app_name = ?", "app")
	seedStoredState(t, s, "user_states", "app_name = ? AND user_id = ?", "app", "user")

	appendStateDelta(t, s, created.Session.ID(), map[string]any{"app:other": 1, "user:other": 1})

	const want = `{"big":9007199254740993,"neg":-9007199254740993,"nested":{"n":1152921504606846977,"list":[9007199254740995,0.1]},"ratio":0.1,"other":1}`
	checkStoredState(t, "app state", readStoredState(t, s, "SELECT state FROM app_states WHERE app_name = ?", "app"), want)
	checkStoredState(t, "user state", readStoredState(t, s, "SELECT state FROM user_states WHERE app_name = ? AND user_id = ?", "app", "user"), want)
}

func TestDatabaseService_Create_KeepsUntouchedSharedStateExact(t *testing.T) {
	// Creating a session with app or user state rewrites the shared rows the
	// same way AppendEvent does, and the session it returns must still hold
	// numbers as float64, as Get does.
	ctx := t.Context()
	s := emptyService(t)
	if _, err := s.Create(ctx, &session.CreateRequest{
		AppName: "app", UserID: "user",
		State: map[string]any{"app:seed": 1, "user:seed": 1},
	}); err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	seedStoredState(t, s, "app_states", "app_name = ?", "app")
	seedStoredState(t, s, "user_states", "app_name = ? AND user_id = ?", "app", "user")

	created, err := s.Create(ctx, &session.CreateRequest{
		AppName: "app", UserID: "user",
		State: map[string]any{"app:other": 1, "user:other": 1},
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	const want = `{"big":9007199254740993,"neg":-9007199254740993,"nested":{"n":1152921504606846977,"list":[9007199254740995,0.1]},"ratio":0.1,"other":1}`
	checkStoredState(t, "app state", readStoredState(t, s, "SELECT state FROM app_states WHERE app_name = ?", "app"), want)
	checkStoredState(t, "user state", readStoredState(t, s, "SELECT state FROM user_states WHERE app_name = ? AND user_id = ?", "app", "user"), want)

	for _, prefix := range []string{"app:", "user:"} {
		v, err := created.Session.State().Get(prefix + "big")
		if err != nil {
			t.Errorf("created session state[%q] error = %v", prefix+"big", err)
			continue
		}
		if _, ok := v.(float64); !ok {
			t.Errorf("created session state[%q] = %[2]v (%[2]T), want float64", prefix+"big", v)
		}
		nested, err := created.Session.State().Get(prefix + "nested")
		if err != nil {
			t.Errorf("created session state[%q] error = %v", prefix+"nested", err)
			continue
		}
		m, ok := nested.(map[string]any)
		if !ok {
			t.Errorf("created session state[%q] = %v (%T), want map", prefix+"nested", nested, nested)
			continue
		}
		if _, ok := m["n"].(float64); !ok {
			t.Errorf(`created session state[%q]["n"] = %v (%T), want float64`, prefix+"nested", m["n"], m["n"])
		}
		if list, ok := m["list"].([]any); !ok || len(list) == 0 {
			t.Errorf(`created session state[%q]["list"] = %v (%T), want non-empty list`, prefix+"nested", m["list"], m["list"])
		} else if _, ok := list[0].(float64); !ok {
			t.Errorf(`created session state[%q]["list"][0] = %v (%T), want float64`, prefix+"nested", list[0], list[0])
		}
	}
}

func TestDatabaseService_Create_ReturnsCallerJSONNumberUnchanged(t *testing.T) {
	// Create returns the state it was given for the keys the request sets.
	// A caller's json.Number must come back as the same json.Number, whether
	// the key is app-, user- or session-scoped, while integers above 2^53
	// already stored under other keys are still returned as float64.
	ctx := t.Context()
	s := emptyService(t)
	if _, err := s.Create(ctx, &session.CreateRequest{
		AppName: "app", UserID: "user",
		State: map[string]any{"app:seed": 1, "user:seed": 1},
	}); err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	seedStoredState(t, s, "app_states", "app_name = ?", "app")
	seedStoredState(t, s, "user_states", "app_name = ? AND user_id = ?", "app", "user")

	const id = "9007199254740993"
	created, err := s.Create(ctx, &session.CreateRequest{
		AppName: "app", UserID: "user",
		State: map[string]any{
			"app:id":  json.Number(id),
			"user:id": json.Number(id),
			"id":      json.Number(id),
		},
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	for _, key := range []string{"app:id", "user:id", "id"} {
		v, err := created.Session.State().Get(key)
		if err != nil {
			t.Errorf("created session state[%q] error = %v", key, err)
			continue
		}
		if v != any(json.Number(id)) {
			t.Errorf("created session state[%q] = %#v (%T), want json.Number(%q)", key, v, v, id)
		}
	}
	for _, key := range []string{"app:big", "user:big"} {
		v, err := created.Session.State().Get(key)
		if err != nil {
			t.Errorf("created session state[%q] error = %v", key, err)
			continue
		}
		if _, ok := v.(float64); !ok {
			t.Errorf("created session state[%q] = %[2]v (%[2]T), want float64", key, v)
		}
	}

	// The stored rows keep the exact stored integers and write the new ID exactly.
	const want = `{"big":9007199254740993,"neg":-9007199254740993,"nested":{"n":1152921504606846977,"list":[9007199254740995,0.1]},"ratio":0.1,"id":9007199254740993}`
	checkStoredState(t, "app state", readStoredState(t, s, "SELECT state FROM app_states WHERE app_name = ?", "app"), want)
	checkStoredState(t, "user state", readStoredState(t, s, "SELECT state FROM user_states WHERE app_name = ? AND user_id = ?", "app", "user"), want)
	checkStoredState(t, "session state", readStoredState(t, s, "SELECT state FROM sessions WHERE id = ?", created.Session.ID()), `{"id":9007199254740993}`)
}
