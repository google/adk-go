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

// Package sessiontestsuite provides a reusable, backend-agnostic test
// suite for verifying session.Service implementations.
package sessiontestsuite

import (
	"errors"
	"maps"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

// ExpectedSession represents a snapshot of a session's public state for test comparisons.
type ExpectedSession struct {
	AppName   string
	UserID    string
	SessionID string
	State     map[string]any
	Events    []*session.Event
}

// Snapshot extracts values from ANY session.Session implementation.
func Snapshot(s session.Session) ExpectedSession {
	if s == nil {
		return ExpectedSession{}
	}

	state := make(map[string]any)
	if s.State() != nil {
		maps.Insert(state, s.State().All())
	}

	var events []*session.Event
	if s.Events() != nil {
		for e := range s.Events().All() {
			events = append(events, e)
		}
	}

	return ExpectedSession{
		AppName:   s.AppName(),
		UserID:    s.UserID(),
		SessionID: s.ID(),
		State:     state,
		Events:    events,
	}
}

// SuiteOptions holds configuration for adaptive test runs.
type SuiteOptions struct {
	SupportsUserProvidedSessionID bool
	ProvidesServerAssignedEventID bool
	// ChecksRequestedAuthConfigs runs the case that requires AppendEvent to
	// refuse an event whose requested auth config does not decode as a
	// toolauth.Config. session.Service does not require that check.
	ChecksRequestedAuthConfigs bool
	// SupportsGetUserState indicates the service implements
	// [session.UserStateGetter]. When false, the GetUserState battery is
	// skipped; the Vertex AI service is the in-tree case, because it exposes
	// user state only as merged into a session.
	SupportsGetUserState bool
	AppName              string
}

// RunServiceTests runs a battery of standard tests against a Session.Service.
func RunServiceTests(t *testing.T, opts SuiteOptions, setup func(t *testing.T) session.Service) {
	testAppName := "testApp"
	if opts.AppName != "" {
		testAppName = opts.AppName
	}
	t.Run("Create", func(t *testing.T) {
		t.Run("full_key", func(t *testing.T) {
			if !opts.SupportsUserProvidedSessionID {
				t.Skip("Skipping full key test: requires user provided session ID support")
			}
			s := setup(t)
			req := &session.CreateRequest{
				AppName:   testAppName,
				UserID:    "testUserID",
				SessionID: "test-session-id",
				State: map[string]any{
					"k": float64(5),
				},
			}

			got, err := s.Create(t.Context(), req)
			if opts.SupportsUserProvidedSessionID {
				if err != nil {
					t.Fatalf("Create() error = %v, wantErr %v", err, false)
				}
				if got.Session.AppName() != req.AppName {
					t.Errorf("AppName got: %v, want: %v", got.Session.AppName(), req.AppName)
				}
				if got.Session.UserID() != req.UserID {
					t.Errorf("UserID got: %v, want: %v", got.Session.UserID(), req.UserID)
				}
				if got.Session.ID() != req.SessionID {
					t.Errorf("SessionID got: %v, want: %v", got.Session.ID(), req.SessionID)
				}
			} else {
				if err == nil {
					t.Fatalf("Expected error for user-provided SessionID")
				}
			}
		})

		t.Run("generated_session_id", func(t *testing.T) {
			s := setup(t)
			req := &session.CreateRequest{
				AppName: testAppName,
				UserID:  "testUserID",
				State:   map[string]any{"k": float64(5)},
			}

			got, err := s.Create(t.Context(), req)
			if err != nil {
				t.Fatalf("Create() error = %v", err)
			}
			if got.Session.ID() == "" {
				t.Errorf("Expected generated SessionID, got empty")
			}
		})

		t.Run("when_already_exists,_it_fails", func(t *testing.T) {
			s := setup(t)
			req := &session.CreateRequest{
				AppName: testAppName,
				UserID:  "testUserID",
			}

			got1, err := s.Create(t.Context(), req)
			if err != nil {
				t.Fatalf("First Create() failed: %v", err)
			}

			req2 := &session.CreateRequest{
				AppName:   req.AppName,
				UserID:    req.UserID,
				SessionID: got1.Session.ID(),
			}

			_, err = s.Create(t.Context(), req2)
			if opts.SupportsUserProvidedSessionID {
				if err == nil {
					t.Errorf("Expected failure when creating duplicate session")
				}
			} else {
				if err == nil {
					t.Errorf("Expected failure (unsupported or duplicate)")
				}
			}
		})
	})

	t.Run("Get", func(t *testing.T) {
		t.Run("ok", func(t *testing.T) {
			s := setup(t)
			req := &session.CreateRequest{
				AppName: testAppName,
				UserID:  "testUserID",
				State:   map[string]any{"k1": "v1"},
			}
			created, err := s.Create(t.Context(), req)
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}

			got, err := s.Get(t.Context(), &session.GetRequest{
				AppName:   req.AppName,
				UserID:    req.UserID,
				SessionID: created.Session.ID(),
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}

			snap := Snapshot(got.Session)
			if snap.AppName != req.AppName {
				t.Errorf("Get AppName = %v, want %v", snap.AppName, req.AppName)
			}
			if snap.UserID != req.UserID {
				t.Errorf("Get UserID = %v, want %v", snap.UserID, req.UserID)
			}
			if snap.State["k1"] != "v1" {
				t.Errorf("Get State[k1] = %v, want v1", snap.State["k1"])
			}
		})

		t.Run("error_when_not_found", func(t *testing.T) {
			s := setup(t)
			_, err := s.Get(t.Context(), &session.GetRequest{
				AppName:   "nonExistent",
				UserID:    "user",
				SessionID: "s1",
			})
			if err == nil {
				t.Errorf("Expected error for non-existent session")
			}
		})

		t.Run("get_session_respects_user_id", func(t *testing.T) {
			s := setup(t)
			ctx := t.Context()

			c1, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Create user1 failed: %v", err)
			}

			err = s.AppendEvent(ctx, c1.Session, &session.Event{
				ID:           "event1",
				Author:       "user",
				InvocationID: "inv1",
			})
			if err != nil {
				t.Fatalf("AppendEvent failed: %v", err)
			}

			_, err = s.Get(ctx, &session.GetRequest{
				AppName:   testAppName,
				UserID:    "user2",
				SessionID: c1.Session.ID(),
			})
			if err == nil {
				t.Errorf("Expected error or not found when getting session with wrong UserID")
			}
		})

		t.Run("with_config_filters", func(t *testing.T) {
			s := setup(t)
			ctx := t.Context()
			req := &session.CreateRequest{AppName: testAppName, UserID: "user1"}
			if opts.SupportsUserProvidedSessionID {
				req.SessionID = "s1"
			}
			created, err := s.Create(ctx, req)
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}

			numTestEvents := 5
			var timestamps []time.Time
			baseTime := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)

			for i := 1; i <= numTestEvents; i++ {
				ts := baseTime.Add(time.Duration(i) * time.Second)
				timestamps = append(timestamps, ts)
				event := &session.Event{
					ID:           strconv.Itoa(i),
					Author:       "user",
					InvocationID: "inv1",
					Timestamp:    ts,
				}
				if err := s.AppendEvent(ctx, created.Session, event); err != nil {
					t.Fatalf("AppendEvent failed: %v", err)
				}
			}

			gotNormal, err := s.Get(ctx, &session.GetRequest{AppName: testAppName, UserID: "user1", SessionID: created.Session.ID()})
			if err != nil {
				t.Fatalf("Get error: %v", err)
			}
			if gotNormal.Session.Events().Len() != 5 {
				t.Errorf("Get no filter events len = %d, want 5", gotNormal.Session.Events().Len())
			}

			gotLimit, err := s.Get(ctx, &session.GetRequest{AppName: testAppName, UserID: "user1", SessionID: created.Session.ID(), NumRecentEvents: 3})
			if err != nil {
				t.Fatalf("Get error: %v", err)
			}
			if gotLimit.Session.Events().Len() != 3 {
				t.Errorf("Get NumRecentEvents len = %d, want 3", gotLimit.Session.Events().Len())
			}

			gotAfter, err := s.Get(ctx, &session.GetRequest{AppName: testAppName, UserID: "user1", SessionID: created.Session.ID(), After: timestamps[1]})
			if err != nil {
				t.Fatalf("Get error: %v", err)
			}
			if gotAfter.Session.Events().Len() != 4 {
				t.Errorf("Get After filter events len = %d, want 4", gotAfter.Session.Events().Len())
			}

			gotCombined, err := s.Get(ctx, &session.GetRequest{AppName: testAppName, UserID: "user1", SessionID: created.Session.ID(), NumRecentEvents: 2, After: timestamps[0]})
			if err != nil {
				t.Fatalf("Get error: %v", err)
			}
			if gotCombined.Session.Events().Len() != 2 {
				t.Errorf("Get Combined filters len = %d, want 2", gotCombined.Session.Events().Len())
			}
		})

		// ExcludeEvents is part of the Get contract, as num_recent_events=0
		// is in adk-python, so every Service runs this case.
		t.Run("exclude_events", func(t *testing.T) {
			s := setup(t)
			ctx := t.Context()
			created, err := s.Create(ctx, &session.CreateRequest{
				AppName: testAppName,
				UserID:  "user1",
				State:   map[string]any{"k1": "v1", session.KeyPrefixApp + "a": "app", session.KeyPrefixUser + "u": "user"},
			})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}
			if err := s.AppendEvent(ctx, created.Session, &session.Event{ID: "1", Author: "user", InvocationID: "inv1", Timestamp: time.Now()}); err != nil {
				t.Fatalf("AppendEvent failed: %v", err)
			}

			// The filters are set too, to show they do not bring events back.
			got, err := s.Get(ctx, &session.GetRequest{AppName: testAppName, UserID: "user1", SessionID: created.Session.ID(), ExcludeEvents: true, NumRecentEvents: 5, After: time.Unix(0, 0)})
			if err != nil {
				t.Fatalf("Get(ExcludeEvents) error = %v", err)
			}
			if n := got.Session.Events().Len(); n != 0 {
				t.Errorf("Get(ExcludeEvents) events len = %d, want 0", n)
			}
			// State still carries the merged app and user state.
			snap := Snapshot(got.Session)
			for k, want := range map[string]any{"k1": "v1", session.KeyPrefixApp + "a": "app", session.KeyPrefixUser + "u": "user"} {
				if snap.State[k] != want {
					t.Errorf("Get(ExcludeEvents) State[%q] = %v, want %v", k, snap.State[k], want)
				}
			}

			_, err = s.Get(ctx, &session.GetRequest{AppName: testAppName, UserID: "user1", SessionID: "missing", ExcludeEvents: true})
			if !errors.Is(err, session.ErrNotFound) {
				t.Errorf("Get(ExcludeEvents, missing session) error = %v, want session.ErrNotFound", err)
			}
		})
	})

	t.Run("List", func(t *testing.T) {
		s := setup(t)
		ctx := t.Context()

		_, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
		if err != nil {
			t.Fatalf("Create user1 session1 failed: %v", err)
		}
		_, err = s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
		if err != nil {
			t.Fatalf("Create user1 session2 failed: %v", err)
		}

		_, err = s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user2"})
		if err != nil {
			t.Fatalf("Create user2 failed: %v", err)
		}

		got1, err := s.List(ctx, &session.ListRequest{AppName: testAppName, UserID: "user1"})
		if err != nil {
			t.Fatalf("List user1 failed: %v", err)
		}
		if len(got1.Sessions) != 2 {
			t.Errorf("List user1 len = %d, want 2", len(got1.Sessions))
		}

		got2, err := s.List(ctx, &session.ListRequest{AppName: testAppName, UserID: "user2"})
		if err != nil {
			t.Fatalf("List user2 failed: %v", err)
		}
		if len(got2.Sessions) != 1 {
			t.Errorf("List user2 len = %d, want 1", len(got2.Sessions))
		}

		got3, err := s.List(ctx, &session.ListRequest{AppName: testAppName, UserID: "nonExistent"})
		if err != nil {
			t.Fatalf("List nonExistent failed: %v", err)
		}
		if len(got3.Sessions) != 0 {
			t.Errorf("List nonExistent len = %d, want 0", len(got3.Sessions))
		}

		gotAll, err := s.List(ctx, &session.ListRequest{AppName: testAppName})
		if err != nil {
			t.Fatalf("List all users failed: %v", err)
		}
		if len(gotAll.Sessions) != 3 {
			t.Errorf("List all users len = %d, want 3", len(gotAll.Sessions))
		}
	})

	t.Run("Delete", func(t *testing.T) {
		s := setup(t)
		ctx := t.Context()

		created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
		if err != nil {
			t.Fatalf("Setup: Create failed: %v", err)
		}

		err = s.Delete(ctx, &session.DeleteRequest{
			AppName:   testAppName,
			UserID:    "user1",
			SessionID: created.Session.ID(),
		})
		if err != nil {
			t.Fatalf("Delete() error = %v", err)
		}

		_, err = s.Get(ctx, &session.GetRequest{
			AppName:   testAppName,
			UserID:    "user1",
			SessionID: created.Session.ID(),
		})
		if err == nil {
			t.Errorf("Expected error when getting deleted session")
		} else if !errors.Is(err, session.ErrNotFound) {
			// A Service that reports a missing session as a plain error leaves
			// callers unable to tell it from a storage failure, so the REST
			// layer answers 500 where it owes the client a 404.
			t.Errorf("Get(deleted session) error = %v, want an error wrapping session.ErrNotFound", err)
		}

		if opts.SupportsUserProvidedSessionID {
			err = s.Delete(ctx, &session.DeleteRequest{
				AppName:   testAppName,
				UserID:    "user1",
				SessionID: "nonExistent",
			})
			if err != nil {
				if st, ok := status.FromError(err); ok {
					// VertexAI fails on Delete when the sessionID is not found, we accept that
					if st.Code() != codes.InvalidArgument {
						t.Errorf("Delete() non-existent gRPC code = %v, want InvalidArgument", st.Code())
					}
				} else {
					t.Errorf("Delete() non-existent error = %v, want nil or gRPC InvalidArgument", err)
				}
			}
		}
	})

	t.Run("delete_session_respects_user_id", func(t *testing.T) {
		s := setup(t)
		ctx := t.Context()

		c1, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
		if err != nil {
			t.Fatalf("Create user1 failed: %v", err)
		}

		// A delete by a different user must not remove user1's session. Backends
		// may either error or no-op; the invariant is that the session survives.
		_ = s.Delete(ctx, &session.DeleteRequest{
			AppName:   testAppName,
			UserID:    "user2",
			SessionID: c1.Session.ID(),
		})

		if _, err := s.Get(ctx, &session.GetRequest{
			AppName:   testAppName,
			UserID:    "user1",
			SessionID: c1.Session.ID(),
		}); err != nil {
			t.Errorf("session was removed by a different user's delete: %v", err)
		}
	})

	t.Run("AppendEvent", func(t *testing.T) {
		t.Run("when_session_not_found_should_fail", func(t *testing.T) {
			s := setup(t)
			ctx := t.Context()

			m := &mockSession{appName: testAppName, userID: "user1", id: "nonExistent"}
			event := &session.Event{ID: "event1", Author: "user", InvocationID: "inv1"}

			err := s.AppendEvent(ctx, m, event)
			if err == nil {
				t.Errorf("AppendEvent() expected error for non-existent session, got nil")
			}
		})

		t.Run("when_session_deleted_returns_ErrNotFound", func(t *testing.T) {
			s := setup(t)
			ctx := t.Context()

			created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}
			if err := s.Delete(ctx, &session.DeleteRequest{
				AppName:   testAppName,
				UserID:    "user1",
				SessionID: created.Session.ID(),
			}); err != nil {
				t.Fatalf("Setup: Delete failed: %v", err)
			}

			// Unlike the case above, this passes the service a session of its
			// own type, so it reaches the storage lookup instead of stopping at
			// a type check. A session can disappear between a caller reading it
			// and appending to it — the REST UpdateSessionHandler does exactly
			// that Get-then-append — and the handler owes the client a 404 for
			// it, which it can only tell from a storage failure by the sentinel.
			err = s.AppendEvent(ctx, created.Session, &session.Event{
				ID:           "event1",
				Author:       "user",
				InvocationID: "inv1",
			})
			if err == nil {
				t.Fatalf("AppendEvent(deleted session) error = nil, want an error wrapping session.ErrNotFound")
			}
			if !errors.Is(err, session.ErrNotFound) {
				t.Errorf("AppendEvent(deleted session) error = %v, want an error wrapping session.ErrNotFound", err)
			}
		})

		t.Run("ok", func(t *testing.T) {
			s := setup(t)
			ctx := t.Context()

			created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}

			event := &session.Event{
				ID:           "new_event1",
				Author:       "user",
				InvocationID: "inv1",
			}
			err = s.AppendEvent(ctx, created.Session, event)
			if err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			got, err := s.Get(ctx, &session.GetRequest{
				AppName:   testAppName,
				UserID:    "user1",
				SessionID: created.Session.ID(),
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}

			snap := Snapshot(got.Session)
			if len(snap.Events) != 1 {
				t.Errorf("Expected 1 event, got %d", len(snap.Events))
			} else {
				if !opts.ProvidesServerAssignedEventID && snap.Events[0].ID != event.ID {
					t.Errorf("Event ID mismatch: got %v, want %v", snap.Events[0].ID, event.ID)
				}
			}
		})

		t.Run("compaction_record_round_trips", func(t *testing.T) {
			// A context-compaction summary carries its content only on
			// Actions.Compaction: LLMResponse.Content is nil and there is no
			// state or artifact delta. A backend that persists events by
			// looking only at content or deltas drops it silently, and the
			// session comes back with no summary and no record that compaction
			// ran, so the same range is summarized and billed again on every
			// later trigger.
			s := setup(t)
			ctx := t.Context()

			created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}

			// Nanosecond precision on purpose. A millisecond-truncated fixture
			// cannot tell a backend that keeps the record faithfully from one
			// that rounds it, and rounding here is not cosmetic: a reference
			// that stops matching its event is read as no hole at all, so a
			// summary that never saw that event covers it and it is dropped
			// from every later prompt.
			start := time.Date(2026, 3, 4, 5, 6, 7, 123456789, time.UTC)
			end := start.Add(5*time.Second + 987*time.Nanosecond)
			event := &session.Event{
				ID:           "compaction_event",
				Author:       "user",
				InvocationID: "inv-compaction",
				Actions: session.EventActions{
					Compaction: &session.EventCompaction{
						StartTimestamp:   start,
						EndTimestamp:     end,
						CompactedContent: genai.NewContentFromText("summary of earlier turns", "model"),
						ExcludedEvents: []session.EventRef{
							{InvocationID: "inv-1", Timestamp: start},
							{InvocationID: "inv-2", Timestamp: end},
						},
					},
				},
			}
			if err := s.AppendEvent(ctx, created.Session, event); err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			got, err := s.Get(ctx, &session.GetRequest{
				AppName:   testAppName,
				UserID:    "user1",
				SessionID: created.Session.ID(),
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}

			snap := Snapshot(got.Session)
			if len(snap.Events) != 1 {
				t.Fatalf("Expected 1 event, got %d", len(snap.Events))
			}
			c := snap.Events[0].Actions.Compaction
			if c == nil {
				t.Fatal("Actions.Compaction was not persisted, so the summary is unrecoverable")
			}
			if !c.StartTimestamp.Equal(start) || !c.EndTimestamp.Equal(end) {
				t.Errorf("compaction range = [%v, %v], want [%v, %v]", c.StartTimestamp, c.EndTimestamp, start, end)
			}
			if got, want := textOf(c.CompactedContent), "summary of earlier turns"; got != want {
				t.Errorf("compacted content = %q, want %q", got, want)
			}
			// The covered set is what prompt assembly deletes on. A backend
			// that drops it leaves a record whose range still spans the covered
			// turns, so the summary silently widens to everything in between.
			want := []session.EventRef{
				{InvocationID: "inv-1", Timestamp: start},
				{InvocationID: "inv-2", Timestamp: end},
			}
			if diff := cmp.Diff(want, c.ExcludedEvents); diff != "" {
				t.Errorf("excluded events mismatch (-want +got):\n%s", diff)
			}
		})

		t.Run("requested_auth_configs_round_trip", func(t *testing.T) {
			// A pending credential request is recorded only on the event that
			// made it. The user may answer after a restart or on another
			// server, and a backend that drops the config leaves nothing to
			// match the answer against.
			s := setup(t)
			ctx := t.Context()

			created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}
			requested := func() map[string]toolauth.Config {
				return map[string]toolauth.Config{"call-1": {
					AuthScheme: toolauth.Scheme{
						Type: toolauth.SchemeTypeOAuth2,
						Flows: &toolauth.OAuthFlows{AuthorizationCode: &toolauth.OAuthFlow{
							AuthorizationURL: "https://example.com/authorize",
							TokenURL:         "https://example.com/token",
							Scopes:           map[string]string{"read": "Read"},
						}},
					},
					RawAuthCredential: &toolauth.Credential{
						AuthType: toolauth.CredentialTypeOAuth2,
						OAuth2:   &toolauth.OAuth2Auth{ClientID: "cid", TokenEndpointAuthMethod: "client_secret_basic"},
					},
					CredentialKey: "my_tool_tokens",
				}}
			}
			event := &session.Event{
				ID:           "auth_request_event",
				Author:       "agent",
				InvocationID: "inv-auth",
				Actions:      session.EventActions{RequestedAuthConfigs: requested()},
			}
			if err := s.AppendEvent(ctx, created.Session, event); err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			got, err := s.Get(ctx, &session.GetRequest{
				AppName:   testAppName,
				UserID:    "user1",
				SessionID: created.Session.ID(),
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}

			snap := Snapshot(got.Session)
			if len(snap.Events) != 1 {
				t.Fatalf("Expected 1 event, got %d", len(snap.Events))
			}
			if diff := cmp.Diff(requested(), snap.Events[0].Actions.RequestedAuthConfigs); diff != "" {
				t.Errorf("RequestedAuthConfigs mismatch after a round trip (-want +got):\n%s", diff)
			}
		})

		t.Run("requested_auth_config_that_does_not_decode_is_refused", func(t *testing.T) {
			// A toolauth.Config struct literal is not checked when it is
			// built, and its encoder accepts configs its decoder refuses. A
			// backend that stored one could not read the session back. A
			// backend that opts in refuses the append, even if it never
			// decodes.
			if !opts.ChecksRequestedAuthConfigs {
				t.Skip("Skipping: the backend does not check requested auth configs on append")
			}
			s := setup(t)
			for _, tc := range []struct {
				name   string
				config toolauth.Config
			}{
				{
					name:   "zero_scheme",
					config: toolauth.Config{CredentialKey: "k"},
				},
				{
					name: "oauth2_flow_without_urls",
					config: toolauth.Config{AuthScheme: toolauth.Scheme{
						Type:  toolauth.SchemeTypeOAuth2,
						Flows: &toolauth.OAuthFlows{AuthorizationCode: &toolauth.OAuthFlow{}},
					}},
				},
				{
					name: "credential_without_auth_type",
					config: toolauth.Config{
						AuthScheme:        toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Key"},
						RawAuthCredential: &toolauth.Credential{APIKey: "k"},
					},
				},
			} {
				t.Run(tc.name, func(t *testing.T) {
					ctx := t.Context()

					created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
					if err != nil {
						t.Fatalf("Setup: Create failed: %v", err)
					}
					event := &session.Event{
						ID:           "bad_auth_request_event",
						Author:       "agent",
						InvocationID: "inv-auth",
						Actions: session.EventActions{
							RequestedAuthConfigs: map[string]toolauth.Config{"call-1": tc.config},
						},
					}
					if err := s.AppendEvent(ctx, created.Session, event); err == nil {
						t.Error("AppendEvent() succeeded, want an error for a request that does not decode")
					}

					got, err := s.Get(ctx, &session.GetRequest{
						AppName:   testAppName,
						UserID:    "user1",
						SessionID: created.Session.ID(),
					})
					if err != nil {
						t.Fatalf("Get() after the refused append failed: %v", err)
					}
					if n := got.Session.Events().Len(); n != 0 {
						t.Errorf("Get() returned %d events, want 0", n)
					}
					if n := created.Session.Events().Len(); n != 0 {
						t.Errorf("the caller's session holds %d events after the refused append, want 0", n)
					}
				})
			}
		})

		t.Run("a_hole_still_names_its_event_after_a_round_trip", func(t *testing.T) {
			// The previous case checks the record survives. This checks the
			// record and the events still agree about which event is which,
			// which is a separate property and the one that loses conversation
			// when it fails.
			//
			// A hole names an event by invocation and timestamp. The reference
			// is written from an event the caller read back, and matched later
			// against that same event read back again. A backend that keeps
			// event timestamps and record payloads in different precision
			// domains breaks the match, and a hole that stops matching is read
			// as no hole at all: the summary covers an event it never saw, and
			// that turn is gone from every later prompt.
			//
			// What this catches is divergence, not rounding. A backend that
			// rounds the event and every reference derived from it to the same
			// resolution stays consistent and passes, whatever that resolution
			// is. A backend that keeps the two in different precision domains,
			// or that rounds the event on read while the record keeps what the
			// client wrote, does not.
			//
			// Compaction itself compares at microsecond granularity, which is
			// what the assertion below mirrors.
			s := setup(t)
			ctx := t.Context()

			created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}

			turn := &session.Event{Author: "user", InvocationID: "inv-hole", Timestamp: time.Date(2026, 3, 4, 5, 6, 7, 123456789, time.UTC)}
			if err := s.AppendEvent(ctx, created.Session, turn); err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			// The reference is built from the caller's own event, not from the
			// event read back.
			//
			// Building it from the read-back copy is what this used to do, and
			// it cannot fail: the reference inherits whatever rounding the
			// backend applied, so both sides of the comparison move together
			// and a backend that mangles timestamps still passes. In production
			// the producer holds the in-memory event when it names a hole, and
			// the stored copy is whatever the backend made of it. That mismatch
			// is the thing worth checking.
			//
			// It still cannot fail on a backend that truncates the caller's
			// event in place, session/database among them, because there the
			// two sides are the same object and agree by construction. That is
			// a property of those backends rather than a gap here. It is
			// load-bearing on one that restamps on read instead, which is what
			// session/vertexai does, and that is the backend the question was
			// open on.
			readBack := func() []*session.Event {
				t.Helper()
				got, err := s.Get(ctx, &session.GetRequest{AppName: testAppName, UserID: "user1", SessionID: created.Session.ID()})
				if err != nil {
					t.Fatalf("Get() error = %v", err)
				}
				return Snapshot(got.Session).Events
			}

			stored := readBack()
			if len(stored) != 1 {
				t.Fatalf("stored %d events, want 1", len(stored))
			}
			ref := session.EventRef{InvocationID: turn.InvocationID, Timestamp: turn.Timestamp}

			record := &session.Event{
				Author:       "user",
				InvocationID: "inv-summary",
				Actions: session.EventActions{
					Compaction: &session.EventCompaction{
						StartTimestamp:   ref.Timestamp.Add(-time.Hour),
						EndTimestamp:     ref.Timestamp.Add(time.Hour),
						CompactedContent: genai.NewContentFromText("summary", "model"),
						ExcludedEvents:   []session.EventRef{ref},
					},
				},
			}
			if err := s.AppendEvent(ctx, created.Session, record); err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			after := readBack()
			var event *session.Event
			var rng *session.EventCompaction
			for _, ev := range after {
				if ev.Actions.Compaction != nil {
					rng = ev.Actions.Compaction
					continue
				}
				if ev.InvocationID == "inv-hole" {
					event = ev
				}
			}
			if event == nil || rng == nil || len(rng.ExcludedEvents) != 1 {
				t.Fatalf("expected the turn and a record naming one hole, got event=%v record=%v", event, rng)
			}
			got := rng.ExcludedEvents[0]
			if got.InvocationID != event.InvocationID ||
				!got.Timestamp.Truncate(time.Microsecond).Equal(event.Timestamp.Truncate(time.Microsecond)) {
				t.Errorf("the hole no longer names its event after a round trip:\n  hole  = %s @ %v\n  event = %s @ %v",
					got.InvocationID, got.Timestamp, event.InvocationID, event.Timestamp)
			}
		})

		t.Run("a_missing_event_id_is_assigned", func(t *testing.T) {
			// An event built as a struct literal by an agent or a tool never
			// passes through session.NewEvent, so it arrives with no ID. Two
			// such events are indistinguishable to anything that identifies
			// events by ID, and a stored event that cannot be named cannot be
			// referred to by a compaction record either.
			s := setup(t)
			ctx := t.Context()

			created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}

			for range 2 {
				event := &session.Event{Author: "user", InvocationID: "inv1"}
				if err := s.AppendEvent(ctx, created.Session, event); err != nil {
					t.Fatalf("AppendEvent() error = %v", err)
				}
				// Where the server names the event, the caller's struct is not
				// where the name appears. What has to hold everywhere is that
				// the stored event has one, which the read below checks.
				if !opts.ProvidesServerAssignedEventID && event.ID == "" {
					t.Error("AppendEvent left the event without an ID")
				}
			}

			got, err := s.Get(ctx, &session.GetRequest{
				AppName:   testAppName,
				UserID:    "user1",
				SessionID: created.Session.ID(),
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			snap := Snapshot(got.Session)
			if len(snap.Events) != 2 {
				t.Fatalf("stored %d events, want 2", len(snap.Events))
			}
			seen := map[string]bool{}
			for i, ev := range snap.Events {
				if ev.ID == "" {
					t.Errorf("stored event %d has no ID", i)
					continue
				}
				if seen[ev.ID] {
					t.Errorf("stored event %d reuses ID %q", i, ev.ID)
				}
				seen[ev.ID] = true
			}
		})

		t.Run("partial_events_are_not_persisted", func(t *testing.T) {
			s := setup(t)
			ctx := t.Context()

			created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}

			event := &session.Event{
				ID:           "partial_event",
				Author:       "user",
				InvocationID: "inv1",
				LLMResponse: model.LLMResponse{
					Partial: true,
				},
			}
			err = s.AppendEvent(ctx, created.Session, event)
			if err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			got, err := s.Get(ctx, &session.GetRequest{
				AppName:   testAppName,
				UserID:    "user1",
				SessionID: created.Session.ID(),
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}

			snap := Snapshot(got.Session)
			if len(snap.Events) != 0 {
				t.Errorf("Expected 0 events (Partial=true should be skipped), got %d", len(snap.Events))
			}
		})

		t.Run("with_bytes_content", func(t *testing.T) {
			s := setup(t)
			ctx := t.Context()

			created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}

			event := &session.Event{
				ID:           "event_with_bytes",
				Author:       "user",
				InvocationID: "inv1",
				LLMResponse: model.LLMResponse{
					Content: genai.NewContentFromBytes([]byte("test_image_data"), "image/png", "user"),
				},
			}
			err = s.AppendEvent(ctx, created.Session, event)
			if err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			got, err := s.Get(ctx, &session.GetRequest{
				AppName:   testAppName,
				UserID:    "user1",
				SessionID: created.Session.ID(),
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}

			snap := Snapshot(got.Session)
			if len(snap.Events) != 1 {
				t.Fatalf("Expected 1 event, got %d", len(snap.Events))
			}
			gotEvent := snap.Events[0]

			if diff := cmp.Diff(event.LLMResponse.Content, gotEvent.LLMResponse.Content); diff != "" {
				t.Errorf("Content mismatch (-want +got):\n%s", diff)
			}
		})

		t.Run("with_existing_events", func(t *testing.T) {
			s := setup(t)
			ctx := t.Context()

			created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}

			baseTime := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
			event1 := &session.Event{ID: "event1", Author: "user", InvocationID: "inv1", Timestamp: baseTime.Add(1 * time.Second)}
			if err := s.AppendEvent(ctx, created.Session, event1); err != nil {
				t.Fatalf("AppendEvent(1) failed: %v", err)
			}

			event2 := &session.Event{ID: "event2", Author: "user", InvocationID: "inv2", Timestamp: baseTime.Add(2 * time.Second)}
			if err := s.AppendEvent(ctx, created.Session, event2); err != nil {
				t.Fatalf("AppendEvent(2) failed: %v", err)
			}

			got, err := s.Get(ctx, &session.GetRequest{
				AppName:   testAppName,
				UserID:    "user1",
				SessionID: created.Session.ID(),
			})
			if err != nil {
				t.Fatalf("Get() failed: %v", err)
			}

			snap := Snapshot(got.Session)
			if len(snap.Events) != 2 {
				t.Fatalf("Expected 2 events, got %d", len(snap.Events))
			}
			expectedOrder := []string{"inv1", "inv2"}
			for i := range snap.Events {
				if snap.Events[i].InvocationID != expectedOrder[i] {
					t.Errorf("Expected event order for %v, got events with InvocationIDs", expectedOrder)
					break
				}
			}
		})

		t.Run("with_all_fields", func(t *testing.T) {
			s := setup(t)
			ctx := t.Context()

			created, err := s.Create(ctx, &session.CreateRequest{AppName: testAppName, UserID: "user1"})
			if err != nil {
				t.Fatalf("Setup: Create failed: %v", err)
			}

			event := &session.Event{
				ID:                 "event_complete",
				Author:             "user",
				InvocationID:       "inv1",
				LongRunningToolIDs: []string{"tool123"},
				Actions:            session.EventActions{StateDelta: map[string]any{"user:k2": "v2"}},
				LLMResponse: model.LLMResponse{
					Content:      genai.NewContentFromText("test_text", "user"),
					TurnComplete: true,
					Partial:      false,
					ErrorCode:    "error_code",
					ErrorMessage: "error_message",
					Interrupted:  true,
					GroundingMetadata: &genai.GroundingMetadata{
						WebSearchQueries: []string{"query1"},
					},
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:     1,
						CandidatesTokenCount: 1,
						TotalTokenCount:      2,
					},
					CitationMetadata: &genai.CitationMetadata{
						Citations: []*genai.Citation{{Title: "test", URI: "google.com"}},
					},
					CustomMetadata: map[string]any{
						"custom_key": "custom_value",
					},
				},
			}

			err = s.AppendEvent(ctx, created.Session, event)
			if err != nil {
				t.Fatalf("AppendEvent() error = %v", err)
			}

			got, err := s.Get(ctx, &session.GetRequest{
				AppName:   testAppName,
				UserID:    "user1",
				SessionID: created.Session.ID(),
			})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}

			snap := Snapshot(got.Session)
			if len(snap.Events) != 1 {
				t.Fatalf("Expected 1 event, got %d", len(snap.Events))
			}
			gotEvent := snap.Events[0]

			cmpOpts := []cmp.Option{
				cmp.AllowUnexported(session.Event{}),
			}
			if opts.ProvidesServerAssignedEventID {
				cmpOpts = append(cmpOpts, cmpopts.IgnoreFields(session.Event{}, "ID"))
				cmpOpts = append(cmpOpts, cmpopts.IgnoreFields(model.LLMResponse{}, "CitationMetadata", "UsageMetadata"))
			}

			if diff := cmp.Diff(event, gotEvent, cmpOpts...); diff != "" {
				t.Errorf("Event mismatch (-want +got):\n%s", diff)
			}
		})
	})

	t.Run("StateManagement", func(t *testing.T) {
		ctx := t.Context()
		appName := testAppName

		t.Run("app_state_is_shared", func(t *testing.T) {
			s := setup(t)
			s1, _ := s.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1", State: map[string]any{"app:k1": "v1"}})
			if err := s.AppendEvent(ctx, s1.Session, &session.Event{
				ID:           "event1",
				Author:       "user",
				InvocationID: "inv1",
				Actions:      session.EventActions{StateDelta: map[string]any{"app:k2": "v2"}},
			}); err != nil {
				t.Fatalf("AppendEvent failed: %v", err)
			}

			s2, err := s.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u2"})
			if err != nil {
				t.Fatalf("Create user2 failed: %v", err)
			}

			snap := Snapshot(s2.Session)
			if snap.State["app:k1"] != "v1" || snap.State["app:k2"] != "v2" {
				t.Errorf("App state not shared, got: %v", snap.State)
			}
		})

		t.Run("user_state_is_user_specific", func(t *testing.T) {
			s := setup(t)
			s1, _ := s.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1", State: map[string]any{"user:k1": "v1"}})
			if err := s.AppendEvent(ctx, s1.Session, &session.Event{
				ID:           "event1",
				Author:       "user",
				InvocationID: "inv1",
				Actions:      session.EventActions{StateDelta: map[string]any{"user:k2": "v2"}},
			}); err != nil {
				t.Fatalf("AppendEvent failed: %v", err)
			}

			s1b, _ := s.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1"})
			snap1b := Snapshot(s1b.Session)
			if snap1b.State["user:k1"] != "v1" || snap1b.State["user:k2"] != "v2" {
				t.Errorf("User state missing for same user, got: %v", snap1b.State)
			}

			s2, _ := s.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u2"})
			snap2 := Snapshot(s2.Session)
			if _, exists := snap2.State["user:k1"]; exists {
				t.Errorf("User state leaked to user2, got: %v", snap2.State)
			}
		})

		t.Run("session_state_is_not_shared", func(t *testing.T) {
			s := setup(t)
			s1, _ := s.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1", State: map[string]any{"sk1": "v1"}})
			if err := s.AppendEvent(ctx, s1.Session, &session.Event{
				ID:           "event1",
				Author:       "user",
				InvocationID: "inv1",
				Actions:      session.EventActions{StateDelta: map[string]any{"sk2": "v2"}},
			}); err != nil {
				t.Fatalf("AppendEvent failed: %v", err)
			}

			s1b, _ := s.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1"})
			snapS1b := Snapshot(s1b.Session)
			if _, exists := snapS1b.State["sk1"]; exists {
				t.Errorf("Session state leaked between sessions, got: %v", snapS1b.State)
			}
		})

		t.Run("temp_state_is_not_persisted", func(t *testing.T) {
			s := setup(t)
			s1, _ := s.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1"})
			if err := s.AppendEvent(ctx, s1.Session, &session.Event{
				ID:           "event1",
				Author:       "user",
				InvocationID: "inv1",
				Actions:      session.EventActions{StateDelta: map[string]any{"temp:k1": "v1", "sk": "v2"}},
			}); err != nil {
				t.Fatalf("AppendEvent failed: %v", err)
			}

			got, err := s.Get(ctx, &session.GetRequest{AppName: appName, UserID: "u1", SessionID: s1.Session.ID()})
			if err != nil {
				t.Fatalf("Get failed: %v", err)
			}
			snap := Snapshot(got.Session)
			if _, exists := snap.State["temp:k1"]; exists {
				t.Errorf("Temp state leaked to persist step, got: %v", snap.State)
			}
			if snap.State["sk"] != "v2" {
				t.Errorf("Standard state update missing: got %v", snap.State)
			}

			// Session state can never hold a temp: key (ExtractStateDeltas drops
			// them before the merge), so the assertions above cannot fail on their
			// own. The leak lives in the persisted event's Actions.StateDelta.
			if len(snap.Events) != 1 {
				t.Fatalf("read back %d events, want the 1 appended; the temp: assertions below need it", len(snap.Events))
			}
			stored := snap.Events[0]
			if stored == nil {
				t.Fatalf("stored event is nil")
			}
			for k := range stored.Actions.StateDelta {
				if strings.HasPrefix(k, session.KeyPrefixTemp) {
					t.Errorf("temp key leaked into the stored event delta: key %q, delta %v", k, stored.Actions.StateDelta)
				}
			}
			if got := stored.Actions.StateDelta["sk"]; got != "v2" {
				t.Errorf("non-temp key dropped from the stored event delta: got %v, want %q", stored.Actions.StateDelta, "v2")
			}
		})
	})

	if !opts.SupportsGetUserState {
		return
	}

	t.Run("GetUserState", func(t *testing.T) {
		ctx := t.Context()
		appName := testAppName

		// newService returns a fresh service and its user-state capability,
		// checking that the option and the implementation agree.
		newService := func(t *testing.T) (session.Service, session.UserStateGetter) {
			t.Helper()
			svc := setup(t)
			getter, ok := svc.(session.UserStateGetter)
			if !ok {
				t.Fatalf("SupportsGetUserState is set but %T does not implement session.UserStateGetter", svc)
			}
			return svc, getter
		}

		t.Run("no_state_returns_empty_map", func(t *testing.T) {
			_, getter := newService(t)
			resp, err := getter.GetUserState(ctx, &session.GetUserStateRequest{AppName: appName, UserID: "no-such-user"})
			if err != nil {
				t.Fatalf("GetUserState() error = %v", err)
			}
			if len(resp.State) != 0 {
				t.Errorf("GetUserState() state = %v, want empty", resp.State)
			}
		})

		t.Run("reflects_user_state_without_active_session", func(t *testing.T) {
			s, getter := newService(t)
			s1, err := s.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1", State: map[string]any{"user:k1": "v1"}})
			if err != nil {
				t.Fatalf("Create failed: %v", err)
			}
			if err := s.AppendEvent(ctx, s1.Session, &session.Event{
				ID:           "event1",
				Author:       "user",
				InvocationID: "inv1",
				Actions:      session.EventActions{StateDelta: map[string]any{"user:k2": "v2"}},
			}); err != nil {
				t.Fatalf("AppendEvent failed: %v", err)
			}

			resp, err := getter.GetUserState(ctx, &session.GetUserStateRequest{AppName: appName, UserID: "u1"})
			if err != nil {
				t.Fatalf("GetUserState() error = %v", err)
			}
			if resp.State["k1"] != "v1" || resp.State["k2"] != "v2" {
				t.Errorf("GetUserState() state = %v, want k1=v1, k2=v2 (unprefixed)", resp.State)
			}
			if _, exists := resp.State["user:k1"]; exists {
				t.Errorf("GetUserState() state = %v, want no user: prefixed keys", resp.State)
			}
		})

		t.Run("is_scoped_per_user", func(t *testing.T) {
			s, getter := newService(t)
			if _, err := s.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1", State: map[string]any{"user:k1": "v1"}}); err != nil {
				t.Fatalf("Create failed: %v", err)
			}

			resp, err := getter.GetUserState(ctx, &session.GetUserStateRequest{AppName: appName, UserID: "u2"})
			if err != nil {
				t.Fatalf("GetUserState() error = %v", err)
			}
			if _, exists := resp.State["k1"]; exists {
				t.Errorf("GetUserState() leaked user1 state to user2, got: %v", resp.State)
			}
		})

		t.Run("rejects_missing_identifiers", func(t *testing.T) {
			_, getter := newService(t)
			for _, req := range []*session.GetUserStateRequest{
				nil,
				{AppName: appName},
				{UserID: "u1"},
			} {
				if _, err := getter.GetUserState(ctx, req); err == nil {
					t.Errorf("GetUserState(%+v) error = nil, want a validation error", req)
				}
			}
		})
	})
}

type mockSession struct {
	appName string
	userID  string
	id      string
}

func (m *mockSession) ID() string                { return m.id }
func (m *mockSession) AppName() string           { return m.appName }
func (m *mockSession) UserID() string            { return m.userID }
func (m *mockSession) State() session.State      { return nil }
func (m *mockSession) Events() session.Events    { return nil }
func (m *mockSession) LastUpdateTime() time.Time { return time.Now() }

// textOf concatenates the text parts of c.
func textOf(c *genai.Content) string {
	if c == nil {
		return ""
	}
	var b strings.Builder
	for _, p := range c.Parts {
		if p != nil {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}
