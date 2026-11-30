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

package session_test

import (
	"errors"
	"maps"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

var (
	identityT1 = time.Date(2026, time.January, 1, 12, 1, 0, 0, time.UTC)
	identityT2 = identityT1.Add(time.Minute)
)

// identityEventIDs returns the IDs of s's events in order.
func identityEventIDs(s session.Session) []string {
	var ids []string
	for ev := range s.Events().All() {
		ids = append(ids, ev.ID)
	}
	return ids
}

func TestInMemoryService_EmptyUserID_CRUDAndAppend(t *testing.T) {
	ctx := t.Context()
	svc := session.InMemoryService()

	if _, err := svc.Create(ctx, &session.CreateRequest{AppName: "", UserID: "", SessionID: "s1"}); err == nil {
		t.Errorf("Create(AppName: %q) error = nil, want an error", "")
	}

	anon, err := svc.Create(ctx, &session.CreateRequest{
		AppName: "app", UserID: "", SessionID: "s1",
		State: map[string]any{"user:role": "anon", "sk": "empty"},
	})
	if err != nil {
		t.Fatalf("Create(UserID: %q) error = %v", "", err)
	}
	member, err := svc.Create(ctx, &session.CreateRequest{
		AppName: "app", UserID: "u1", SessionID: "s1",
		State: map[string]any{"user:role": "member", "sk": "u1val"},
	})
	if err != nil {
		t.Fatalf("Create(UserID: %q) error = %v", "u1", err)
	}
	if err := svc.AppendEvent(ctx, anon.Session, &session.Event{
		ID: "e_anon", Author: "user", Timestamp: identityT1,
		Actions: session.EventActions{StateDelta: map[string]any{"user:step": "1"}},
	}); err != nil {
		t.Fatalf("AppendEvent(e_anon) error = %v", err)
	}
	if err := svc.AppendEvent(ctx, member.Session, &session.Event{
		ID: "e_u1", Author: "user", Timestamp: identityT2,
		Actions: session.EventActions{StateDelta: map[string]any{"user:step": "9"}},
	}); err != nil {
		t.Fatalf("AppendEvent(e_u1) error = %v", err)
	}
	anonState := map[string]any{"user:role": "anon", "user:step": "1", "sk": "empty"}
	memberState := map[string]any{"user:role": "member", "user:step": "9", "sk": "u1val"}

	got, err := svc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "", SessionID: "s1"})
	if err != nil {
		t.Fatalf("Get(UserID: %q) error = %v", "", err)
	}
	if got.Session.UserID() != "" {
		t.Errorf("Get(UserID: %q) UserID() = %q, want %q", "", got.Session.UserID(), "")
	}
	if diff := cmp.Diff(anonState, maps.Collect(got.Session.State().All())); diff != "" {
		t.Errorf("Get(UserID: %q) state mismatch (-want +got):\n%s", "", diff)
	}
	if diff := cmp.Diff([]string{"e_anon"}, identityEventIDs(got.Session)); diff != "" {
		t.Errorf("Get(UserID: %q) event IDs mismatch (-want +got):\n%s", "", diff)
	}

	type listed struct {
		UserID, ID string
		Events     int
		State      map[string]any
	}
	list := func(req *session.ListRequest) []listed {
		t.Helper()
		resp, err := svc.List(ctx, req)
		if err != nil {
			t.Fatalf("List(%+v) error = %v", req, err)
		}
		var out []listed
		for _, s := range resp.Sessions {
			out = append(out, listed{s.UserID(), s.ID(), s.Events().Len(), maps.Collect(s.State().All())})
		}
		return out
	}
	listTests := []struct {
		name string
		req  *session.ListRequest
		want []listed
	}{
		{
			name: "filter empty user id",
			req:  &session.ListRequest{AppName: "app", UserID: "", FilterEmptyUserID: true},
			want: []listed{{"", "s1", 0, anonState}},
		},
		{
			name: "empty user id lists every user",
			req:  &session.ListRequest{AppName: "app", UserID: ""},
			want: []listed{{"", "s1", 0, anonState}, {"u1", "s1", 0, memberState}},
		},
		{
			name: "filter ignored for a non-empty user id",
			req:  &session.ListRequest{AppName: "app", UserID: "u1", FilterEmptyUserID: true},
			want: []listed{{"u1", "s1", 0, memberState}},
		},
	}
	for _, tt := range listTests {
		t.Run(tt.name, func(t *testing.T) {
			if diff := cmp.Diff(tt.want, list(tt.req)); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}
		})
	}

	if err := svc.Delete(ctx, &session.DeleteRequest{AppName: "app", UserID: "", SessionID: "s1"}); err != nil {
		t.Fatalf("Delete(UserID: %q) error = %v", "", err)
	}
	if _, err := svc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "", SessionID: "s1"}); !errors.Is(err, session.ErrNotFound) {
		t.Errorf("Get(UserID: %q) after Delete error = %v, want an error wrapping %v", "", err, session.ErrNotFound)
	}
	kept, err := svc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "u1", SessionID: "s1"})
	if err != nil {
		t.Fatalf("Get(UserID: %q) after Delete(UserID: %q) error = %v", "u1", "", err)
	}
	if diff := cmp.Diff([]string{"e_u1"}, identityEventIDs(kept.Session)); diff != "" {
		t.Errorf("Get(UserID: %q) after Delete(UserID: %q) event IDs mismatch (-want +got):\n%s", "u1", "", diff)
	}
}

func TestInMemoryService_SessionIDWhitespace(t *testing.T) {
	ctx := platform.WithUUIDProvider(t.Context(), func() string { return "gen-uuid-1" })
	svc := session.InMemoryService()
	get := func(sessionID string) (*session.GetResponse, error) {
		return svc.Get(ctx, &session.GetRequest{AppName: "app", UserID: "u1", SessionID: sessionID})
	}

	blank, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u1", SessionID: "  \t\n  "})
	if err != nil {
		t.Fatalf("Create(blank) error = %v", err)
	}
	if got := blank.Session.ID(); got != "gen-uuid-1" {
		t.Errorf("Create(blank) ID() = %q, want %q", got, "gen-uuid-1")
	}

	padded, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u1", SessionID: "  padded-id  ", State: map[string]any{"k": "v1"}})
	if err != nil {
		t.Fatalf("Create(padded) error = %v", err)
	}
	if got := padded.Session.ID(); got != "padded-id" {
		t.Errorf("Create(padded) ID() = %q, want %q", got, "padded-id")
	}

	// U+001C to U+001F are stripped, which strings.TrimSpace keeps.
	_, err = svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u1", SessionID: "\x1fpadded-id\x1c", State: map[string]any{"k": "v2"}})
	if err == nil || err.Error() != "session padded-id already exists" {
		t.Errorf("Create(duplicate) error = %v, want %q", err, "session padded-id already exists")
	}

	for _, id := range []string{"   padded-id ", "\x1fpadded-id"} {
		got, err := get(id)
		if err != nil {
			t.Fatalf("Get(%q) error = %v", id, err)
		}
		if got.Session.ID() != "padded-id" {
			t.Errorf("Get(%q) ID() = %q, want %q", id, got.Session.ID(), "padded-id")
		}
		if diff := cmp.Diff(map[string]any{"k": "v1"}, maps.Collect(got.Session.State().All())); diff != "" {
			t.Errorf("Get(%q) state mismatch (-want +got):\n%s", id, diff)
		}
	}

	if _, err := get("   "); !errors.Is(err, session.ErrNotFound) {
		t.Errorf("Get(blank) error = %v, want an error wrapping %v", err, session.ErrNotFound)
	}
	if err := svc.Delete(ctx, &session.DeleteRequest{AppName: "app", UserID: "u1", SessionID: "   "}); err != nil {
		t.Errorf("Delete(blank) error = %v, want nil", err)
	}
	if _, err := get("padded-id"); err != nil {
		t.Errorf("Get(padded-id) after Delete(blank) error = %v, want nil", err)
	}

	if err := svc.Delete(ctx, &session.DeleteRequest{AppName: "app", UserID: "u1", SessionID: "\tpadded-id "}); err != nil {
		t.Fatalf("Delete(padded) error = %v", err)
	}
	if _, err := get("padded-id"); !errors.Is(err, session.ErrNotFound) {
		t.Errorf("Get(padded-id) after Delete(padded) error = %v, want an error wrapping %v", err, session.ErrNotFound)
	}

	_, err = svc.Get(ctx, &session.GetRequest{AppName: "", UserID: "u1", SessionID: "gen-uuid-1"})
	if err == nil || errors.Is(err, session.ErrNotFound) {
		t.Errorf("Get(AppName: %q) error = %v, want a validation error that does not wrap %v", "", err, session.ErrNotFound)
	}
}
