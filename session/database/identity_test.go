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
	"context"
	"errors"
	"maps"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

var identityTS = time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

// createIdentity creates session sessionID of user "u1" in appName with the
// initial state.
func createIdentity(t *testing.T, svc session.Service, appName, sessionID string, state map[string]any) session.Session {
	t.Helper()
	ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return identityTS })
	resp, err := svc.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1", SessionID: sessionID, State: state})
	if err != nil {
		t.Fatalf("Create(%q, %q) error = %v", appName, sessionID, err)
	}
	return resp.Session
}

// getIdentity reads session sessionID of user "u1" in appName from svc.
func getIdentity(t *testing.T, svc session.Service, appName, sessionID string) session.Session {
	t.Helper()
	resp, err := svc.Get(t.Context(), &session.GetRequest{AppName: appName, UserID: "u1", SessionID: sessionID})
	if err != nil {
		t.Fatalf("Get(%q, %q) error = %v", appName, sessionID, err)
	}
	return resp.Session
}

// identityEventIDs returns the IDs of s's events in order.
func identityEventIDs(s session.Session) []string {
	var ids []string
	for ev := range s.Events().All() {
		ids = append(ids, ev.ID)
	}
	return ids
}

// GORM leaves a zero-valued field out of a struct condition, and Save turns a
// row with a zero primary-key field into an INSERT, so the user "" must be
// named explicitly in every query.
func TestDatabaseService_EmptyUserID_DoesNotTouchOtherUsers(t *testing.T) {
	s := emptyService(t)
	const app = "app-empty-u"
	at := func(sec int64) context.Context {
		return platform.WithTimeProvider(t.Context(), func() time.Time { return time.Unix(sec, 0).UTC() })
	}
	create := func(sec int64, userID, sessionID string, state map[string]any) session.Session {
		t.Helper()
		resp, err := s.Create(at(sec), &session.CreateRequest{AppName: app, UserID: userID, SessionID: sessionID, State: state})
		if err != nil {
			t.Fatalf("Create(%q, %q) error = %v", userID, sessionID, err)
		}
		return resp.Session
	}
	appendDelta := func(sess session.Session, id string, sec int64, delta map[string]any) {
		t.Helper()
		ev := &session.Event{ID: id, Author: "user", Timestamp: time.Unix(sec, 0).UTC(), Actions: session.EventActions{StateDelta: delta}}
		if err := s.AppendEvent(t.Context(), sess, ev); err != nil {
			t.Fatalf("AppendEvent(%q) error = %v", id, err)
		}
	}
	get := func(userID, sessionID string) (session.Session, error) {
		resp, err := s.Get(t.Context(), &session.GetRequest{AppName: app, UserID: userID, SessionID: sessionID})
		if err != nil {
			return nil, err
		}
		return resp.Session, nil
	}
	type row struct {
		UserID, ID string
		State      map[string]any
	}
	list := func(req *session.ListRequest) []row {
		t.Helper()
		resp, err := s.List(t.Context(), req)
		if err != nil {
			t.Fatalf("List(%+v) error = %v", req, err)
		}
		var rows []row
		for _, sess := range resp.Sessions {
			rows = append(rows, row{sess.UserID(), sess.ID(), maps.Collect(sess.State().All())})
		}
		return rows
	}

	anonS1 := create(10, "", "s1", map[string]any{"app:a": "av", "user:role": "anon", "sk": "anon_s1"})
	create(20, "", "s2", map[string]any{"user:extra": "v2", "sk": "anon_s2"})
	u1S1 := create(30, "u1", "s1", map[string]any{"user:role": "member", "sk": "u1_s1"})
	appendDelta(anonS1, "e_anon", 40, map[string]any{"user:role": "anon_updated", "sk": "anon_s1_v2"})
	appendDelta(u1S1, "e_u1", 50, map[string]any{"sk": "u1_s1_v2"})

	anon, err := get("", "s1")
	if err != nil {
		t.Fatalf("Get(\"\", s1) error = %v", err)
	}
	if anon.UserID() != "" || anon.ID() != "s1" {
		t.Errorf("Get(\"\", s1) = user %q, id %q; want user \"\", id \"s1\"", anon.UserID(), anon.ID())
	}
	if diff := cmp.Diff([]string{"e_anon"}, identityEventIDs(anon)); diff != "" {
		t.Errorf("Get(\"\", s1) events mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]any{"app:a": "av", "user:role": "anon_updated", "user:extra": "v2", "sk": "anon_s1_v2"}, maps.Collect(anon.State().All())); diff != "" {
		t.Errorf("Get(\"\", s1) state mismatch (-want +got):\n%s", diff)
	}

	u1State := map[string]any{"app:a": "av", "user:role": "member", "sk": "u1_s1_v2"}
	wantAnon := []row{
		{"", "s2", map[string]any{"app:a": "av", "user:role": "anon_updated", "user:extra": "v2", "sk": "anon_s2"}},
		{"", "s1", map[string]any{"app:a": "av", "user:role": "anon_updated", "user:extra": "v2", "sk": "anon_s1_v2"}},
	}
	if diff := cmp.Diff(wantAnon, list(&session.ListRequest{AppName: app, UserID: "", FilterEmptyUserID: true})); diff != "" {
		t.Errorf("List(UserID: \"\", FilterEmptyUserID: true) mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(append(wantAnon, row{"u1", "s1", u1State}), list(&session.ListRequest{AppName: app, UserID: ""})); diff != "" {
		t.Errorf("List(UserID: \"\") mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]row{{"u1", "s1", u1State}}, list(&session.ListRequest{AppName: app, UserID: "u1", FilterEmptyUserID: true})); diff != "" {
		t.Errorf("List(UserID: \"u1\", FilterEmptyUserID: true) mismatch (-want +got):\n%s", diff)
	}

	if err := s.Delete(t.Context(), &session.DeleteRequest{AppName: app, UserID: "", SessionID: "s1"}); err != nil {
		t.Fatalf("Delete(\"\", s1) error = %v", err)
	}

	if _, err := get("", "s1"); !errors.Is(err, session.ErrNotFound) {
		t.Errorf("Get(\"\", s1) after Delete error = %v, want one wrapping session.ErrNotFound", err)
	}
	late := &session.Event{ID: "e_late", Author: "user", Timestamp: time.Unix(60, 0).UTC(), Actions: session.EventActions{StateDelta: map[string]any{"sk": "late"}}}
	if err := s.AppendEvent(t.Context(), anonS1, late); !errors.Is(err, session.ErrNotFound) {
		t.Errorf("AppendEvent(\"\", s1) after Delete error = %v, want one wrapping session.ErrNotFound", err)
	}
	kept, err := get("u1", "s1")
	if err != nil {
		t.Fatalf("Get(u1, s1) after Delete(\"\", s1) error = %v", err)
	}
	if diff := cmp.Diff([]string{"e_u1"}, identityEventIDs(kept)); diff != "" {
		t.Errorf("Get(u1, s1) after Delete(\"\", s1) events mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(u1State, maps.Collect(kept.State().All())); diff != "" {
		t.Errorf("Get(u1, s1) after Delete(\"\", s1) state mismatch (-want +got):\n%s", diff)
	}
	s2, err := get("", "s2")
	if err != nil {
		t.Fatalf("Get(\"\", s2) after Delete(\"\", s1) error = %v", err)
	}
	if diff := cmp.Diff(wantAnon[0].State, maps.Collect(s2.State().All())); diff != "" {
		t.Errorf("Get(\"\", s2) after Delete(\"\", s1) state mismatch (-want +got):\n%s", diff)
	}
}

// An empty session ID is looked up like any other: Get finds no session and
// Delete deletes none.
func TestDatabaseService_EmptySessionID_GetNotFoundDeleteNoOp(t *testing.T) {
	ctx := t.Context()
	s := emptyService(t)
	createIdentity(t, s, "app", "s1", nil)

	if _, err := s.Get(ctx, &session.GetRequest{AppName: "app", UserID: "u1", SessionID: ""}); !errors.Is(err, session.ErrNotFound) {
		t.Errorf("Get(SessionID: \"\") error = %v, want one wrapping session.ErrNotFound", err)
	}
	if err := s.Delete(ctx, &session.DeleteRequest{AppName: "app", UserID: "u1", SessionID: ""}); err != nil {
		t.Errorf("Delete(SessionID: \"\") error = %v, want nil", err)
	}
	if got := getIdentity(t, s, "app", "s1"); got.ID() != "s1" {
		t.Errorf("Get(s1) after Delete(SessionID: \"\") ID = %q, want \"s1\"", got.ID())
	}
	if _, err := s.Get(ctx, &session.GetRequest{AppName: "", UserID: "u1", SessionID: "s1"}); err == nil || errors.Is(err, session.ErrNotFound) {
		t.Errorf("Get(AppName: \"\") error = %v, want a validation error that does not wrap session.ErrNotFound", err)
	}
}
