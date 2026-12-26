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
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"cloud.google.com/go/rpcreplay"
	"github.com/google/uuid"
	"google.golang.org/api/option"
	"google.golang.org/grpc"
	"google.golang.org/grpc/connectivity"

	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/sessiontestsuite"

	aiplatformpb "cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
)

// if you want to test it for yourself, you can regenerate all by running
// `UPDATE_REPLAYS=true go test --run ./... -v`
// You need a GCP project with enabled Agent Platform API
// and some deployed Agent Engine instances
// To deploy an instance of an application to Agent Engine you can run
// `go run ./cmd/adkgo/adkgo.go  deploy agentengine -e ./examples/agentengine/main.go  -p YOUR-PROJECT -r us-central1 -d . -s "Test01" `
const (
	ProjectID = "adk-go-e2e"
	Location  = "us-central1"
	EngineID  = "1491331942182813696"
	EngineID2 = "6857370898194759680"
	UserID    = "test-user"
)

func Test_vertexaiService(t *testing.T) {
	opts := sessiontestsuite.SuiteOptions{
		SupportsUserProvidedSessionID: true,
		ProvidesServerAssignedEventID: true,
		ChecksRequestedAuthConfigs:    true,
		AppName:                       EngineID,
	} // VertexAI forbids custom IDs
	sessiontestsuite.RunServiceTests(t, opts, func(t *testing.T) session.Service {
		name := strings.ReplaceAll(t.Name(), "/", "_")
		if _, ok := casesWithoutReplay[name]; ok {
			t.Skipf("no recorded Agent Engine traffic for %s; see casesWithoutReplay", name)
		}
		s, _ := emptyService(t, name, false)
		return s
	})
}

// casesWithoutReplay lists shared-suite cases this package cannot run, keyed by
// the replay file they would need. Recording one requires a live Agent Engine,
// so a case added to the suite after the last recording session has no traffic
// to replay and would fail on the missing file rather than on the behavior.
//
// Skipping is not a pass: every entry names where the same behavior is pinned
// instead, and those tests must stay.
var casesWithoutReplay = map[string]string{
	// Pinned offline against the in-process fake backend, by
	// TestAppendEvent_missingSession_wrapsErrNotFound in notfound_test.go.
	"Test_vertexaiService_AppendEvent_when_session_deleted_returns_ErrNotFound": "notfound_test.go",
	// Trimming temp: keys before AppendEvent changes the outbound RPC body, so
	// the recorded Agent Engine replay no longer matches. Pinned offline by
	// TestAppendEvent_stripsTempKeysBeforePersist until a maintainer re-records
	// with UPDATE_REPLAYS=true.
	"Test_vertexaiService_StateManagement_temp_state_is_not_persisted": "append_event_temp_state_test.go",
	// Pinned offline against the in-process fake backend, in both directions
	// and against adk-python's wire value, by
	// TestVertexAiClientRequestedAuthConfigsMatchPython in vertexai_test.go.
	"Test_vertexaiService_AppendEvent_requested_auth_configs_round_trip": "vertexai_test.go",
	// Pinned offline against the in-process fake backends, with the same
	// configs, by TestVertexAiClientRejectsRequestedAuthConfigThatDoesNotEncode
	// and, for the caller's session, by
	// TestAppendEvent_requestedAuthConfigThatDoesNotDecode_leavesSessionUntouched,
	// both in vertexai_test.go.
	"Test_vertexaiService_AppendEvent_requested_auth_config_that_does_not_decode_is_refused": "vertexai_test.go",
	// Pinned offline against the in-process fake backend, including that no
	// ListEvents RPC is sent, by TestGet_excludeEvents_skipsListEvents in
	// notfound_test.go.
	"Test_vertexaiService_Get_exclude_events": "notfound_test.go",
	// Stamping zero-Timestamp events before the AppendEvent RPC (#3086)
	// changes the outbound body: recorded replays are keyed on the
	// zero-time payload (Unix -62135596800) and no longer match. The
	// stamping itself is pinned offline by
	// TestAppendEvent_zeroTimestampIsStamped and
	// TestAppendEvent_explicitTimestampPreserved in
	// append_event_timestamp_test.go, until a maintainer re-records with
	// UPDATE_REPLAYS=true against a live Agent Engine.
	"Test_vertexaiService_AppendEvent_a_hole_still_names_its_event_after_a_round_trip": "append_event_timestamp_test.go",
	"Test_vertexaiService_AppendEvent_a_missing_event_id_is_assigned":                  "append_event_timestamp_test.go",
	"Test_vertexaiService_AppendEvent_compaction_record_round_trips":                   "append_event_timestamp_test.go",
	"Test_vertexaiService_AppendEvent_ok":                                              "append_event_timestamp_test.go",
	"Test_vertexaiService_AppendEvent_with_all_fields":                                 "append_event_timestamp_test.go",
	"Test_vertexaiService_AppendEvent_with_bytes_content":                              "append_event_timestamp_test.go",
	"Test_vertexaiService_Get_get_session_respects_user_id":                            "append_event_timestamp_test.go",
	"Test_vertexaiService_StateManagement_app_state_is_shared":                         "append_event_timestamp_test.go",
	"Test_vertexaiService_StateManagement_session_state_is_not_shared":                 "append_event_timestamp_test.go",
	"Test_vertexaiService_StateManagement_user_state_is_user_specific":                 "append_event_timestamp_test.go",
}

func Test_vertexaiService_AppendEvent_StructuralValidation(t *testing.T) {
	tests := []struct {
		name    string
		session *localSession
		event   *session.Event
		wantErr bool
		offline bool
	}{
		{
			name:    "missing_session_id",
			session: &localSession{appName: EngineID, userID: UserID},
			event:   &session.Event{},
			wantErr: true,
			offline: true,
		},
		{
			name:    "nil_event",
			session: &localSession{appName: EngineID2, userID: "user2", sessionID: "session2"},
			event:   nil,
			wantErr: true,
			offline: true,
		},
		{
			name:    "missing_author",
			session: &localSession{appName: EngineID2, userID: "user2", sessionID: "session2"},
			event: &session.Event{
				Timestamp:    time.Now(),
				InvocationID: uuid.NewString(),
			},
			wantErr: true,
		},
		{
			name:    "missing_invocation_id",
			session: &localSession{appName: EngineID2, userID: "user2", sessionID: "session2"},
			event: &session.Event{
				Timestamp: time.Now(),
				Author:    UserID,
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s, _ := emptyService(t, tt.name, tt.offline)
			ctx := t.Context()
			err := s.AppendEvent(ctx, tt.session, tt.event)
			if (err != nil) != tt.wantErr {
				t.Errorf("AppendEvent() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

type foreignSession struct {
	id      string
	appName string
	userID  string
}

func (s *foreignSession) ID() string                { return s.id }
func (s *foreignSession) AppName() string           { return s.appName }
func (s *foreignSession) UserID() string            { return s.userID }
func (s *foreignSession) State() session.State      { return nil }
func (s *foreignSession) Events() session.Events    { return nil }
func (s *foreignSession) LastUpdateTime() time.Time { return time.Time{} }

var _ session.Session = (*foreignSession)(nil)

func TestAppendEvent_ValidationBeforeRPC(t *testing.T) {
	t.Parallel()

	t.Run("nil session returns error without panic or RPC", func(t *testing.T) {
		t.Parallel()
		s, fake := newFakeService(t)
		err := s.AppendEvent(t.Context(), nil, &session.Event{ID: "e1", Author: "user"})
		if err == nil {
			t.Fatal("AppendEvent(nil session) error = nil, want error")
		}
		if err.Error() != "session is nil" {
			t.Errorf("AppendEvent(nil session) error = %q, want %q", err.Error(), "session is nil")
		}
		if got := fake.appends.Load(); got != 0 {
			t.Errorf("AppendEvent RPCs = %d, want 0", got)
		}
	})

	t.Run("typed nil localSession returns session is nil without panic or RPC", func(t *testing.T) {
		t.Parallel()
		s, fake := newFakeService(t)
		var typedNil *localSession
		err := s.AppendEvent(t.Context(), typedNil, &session.Event{ID: "e1", Author: "user"})
		if err == nil {
			t.Fatal("AppendEvent(typed nil *localSession) error = nil, want error")
		}
		if err.Error() != "session is nil" {
			t.Errorf("AppendEvent(typed nil *localSession) error = %q, want %q", err.Error(), "session is nil")
		}
		if got := fake.appends.Load(); got != 0 {
			t.Errorf("AppendEvent RPCs = %d, want 0", got)
		}
	})

	t.Run("foreign session returns error without calling AppendEvent RPC", func(t *testing.T) {
		t.Parallel()
		s, fake := newFakeService(t)
		foreign := &foreignSession{id: "owned", appName: "123", userID: "user1"}
		err := s.AppendEvent(t.Context(), foreign, &session.Event{ID: "e1", Author: "user"})
		if err == nil {
			t.Fatal("AppendEvent(foreign session) error = nil, want error")
		}
		if !strings.Contains(err.Error(), "only supports sessions created by it") {
			t.Errorf("AppendEvent(foreign session) error = %q, want unsupported-session-type error", err.Error())
		}
		if got := fake.appends.Load(); got != 0 {
			t.Errorf("AppendEvent RPCs = %d, want 0 (must validate session type before remote RPC)", got)
		}
	})

	t.Run("empty session ID returns error without calling AppendEvent RPC", func(t *testing.T) {
		t.Parallel()
		s, fake := newFakeService(t)
		sess := &localSession{appName: "123", userID: "user1", sessionID: "", state: map[string]any{}}
		err := s.AppendEvent(t.Context(), sess, &session.Event{ID: "e1", Author: "user"})
		if err == nil {
			t.Fatal("AppendEvent(empty session ID) error = nil, want error")
		}
		if got := fake.appends.Load(); got != 0 {
			t.Errorf("AppendEvent RPCs = %d, want 0", got)
		}
	})

	t.Run("nil event returns error without calling AppendEvent RPC", func(t *testing.T) {
		t.Parallel()
		s, fake := newFakeService(t)
		sess := &localSession{appName: "123", userID: "user1", sessionID: "owned", state: map[string]any{}}
		err := s.AppendEvent(t.Context(), sess, nil)
		if err == nil {
			t.Fatal("AppendEvent(nil event) error = nil, want error")
		}
		if got := fake.appends.Load(); got != 0 {
			t.Errorf("AppendEvent RPCs = %d, want 0", got)
		}
	})
}

func emptyService(t *testing.T, name string, offline bool) (session.Service, map[string]string) {
	t.Helper()
	replayFile := sanitizeFilename(name)

	var opts []option.ClientOption
	teardown := func() {}
	var err error

	if offline {
		opts = []option.ClientOption{option.WithoutAuthentication()}
	} else {
		var rawOpts []option.ClientOption
		var rawTeardown func()
		rawOpts, rawTeardown, err = setupReplay(t, replayFile)
		if err != nil {
			// A shared-suite case that this backend has no recording for yet.
			// Skipping loudly beats failing the build, but the case is
			// genuinely not covered here until someone regenerates, and a
			// skipped case reports PASS while asserting nothing.
			//
			// The three compaction cases were skipping for exactly that reason
			// and are recorded now. Recording them answered two open questions
			// about this backend: a compaction record does survive the round
			// trip, and a hole still names its event afterwards, so the
			// microsecond normalization holds here.
			if errors.Is(err, os.ErrNotExist) {
				t.Skipf("no replay recording at testdata/%s. Regenerate with: UPDATE_REPLAYS=true go test ./session/vertexai/...", replayFile)
			}
			t.Fatalf("Failed to setup replay: %v", err)
		}
		opts = rawOpts
		teardown = rawTeardown
	}

	v, err := NewSessionService(t.Context(), VertexAIServiceConfig{
		Location:  Location,
		ProjectID: ProjectID,
	}, opts...)
	if err != nil {
		t.Fatalf("%s", err)
	}

	t.Cleanup(func() {
		t.Log("CLEANUP")
		if !offline {
			deleteAll(t, v)
		}
		defer teardown()
	})

	return v, make(map[string]string, 0)
}

func deleteAll(t *testing.T, v session.Service) {
	deleteAllFromApp(t, v, EngineID)
	deleteAllFromApp(t, v, EngineID2)
}

func deleteAllFromApp(t *testing.T, v session.Service, app string) {
	// Not t.Context(): this runs from t.Cleanup, where t.Context() is already
	// canceled, which would fail the List/Delete calls below.
	cleanupCtx := context.Background()
	sessionsResp, err := v.List(cleanupCtx, &session.ListRequest{
		AppName: app,
	})
	if err != nil {
		t.Errorf("error listing session for delete all: %s", err)
		return
	}

	for _, s := range sessionsResp.Sessions {
		if err := deleteSessionRPC(cleanupCtx, v, s.AppName(), s.ID()); err != nil {
			t.Errorf("error deleting session for delete all: %s", err)
		}
	}
}

// deleteSessionRPC issues the DeleteSession RPC directly instead of going
// through the public Delete. Teardown only ever removes sessions it owns, so it
// needs none of Delete's request-level behavior; decoupling the two keeps a
// change to Delete from failing the teardown of every test in this package.
func deleteSessionRPC(ctx context.Context, v session.Service, appName, sessionID string) error {
	svc, ok := v.(*vertexAiService)
	if !ok {
		return fmt.Errorf("unexpected session.Service implementation %T", v)
	}
	reasoningEngine, err := svc.client.getReasoningEngineID(appName)
	if err != nil {
		return err
	}
	lro, err := svc.client.rpcClient.DeleteSession(ctx, &aiplatformpb.DeleteSessionRequest{
		Name: sessionNameByID(sessionID, svc.client, reasoningEngine),
	})
	if err != nil {
		return err
	}
	return lro.Wait(ctx)
}

func setupReplay(t *testing.T, filename string) ([]option.ClientOption, func(), error) {
	filePath := filepath.Join("testdata", filename)
	var grpcOpts []grpc.DialOption
	var clientOpts []option.ClientOption
	var teardown func() error

	if os.Getenv("UPDATE_REPLAYS") == "true" {
		t.Logf("Recording payload to %s", filePath)
		_ = os.MkdirAll("testdata", 0o755)

		rec, err := rpcreplay.NewRecorder(filePath, nil)
		if err != nil {
			return nil, nil, err
		}
		grpcOpts = rec.DialOptions()
		teardown = rec.Close
	} else {
		rep, err := rpcreplay.NewReplayer(filePath)
		if err != nil {
			return nil, nil, err
		}
		conn, err := rep.Connection()
		if err != nil {
			return nil, nil, err
		}
		clientOpts = append(clientOpts, option.WithGRPCConn(conn))
		teardown = rep.Close
	}

	for _, opt := range grpcOpts {
		clientOpts = append(clientOpts, option.WithGRPCDialOption(opt))
	}

	return clientOpts, func() {
		if err := teardown(); err != nil {
			t.Errorf("Failed to close replayer/recorder: %v", err)
		}
	}, nil
}

func sanitizeFilename(name string) string {
	safe := strings.ReplaceAll(name, " ", "_")
	safe = strings.ReplaceAll(safe, ",", "_")
	safe = strings.ReplaceAll(safe, "/", "-")
	return safe + ".replay"
}

func Test_trimTempDeltaState_PreservesInputEvent(t *testing.T) {
	event := &session.Event{
		ID: "event1",
		Actions: session.EventActions{
			StateDelta: map[string]any{
				"temp:k1": "v1",
				"sk":      "v2",
			},
		},
	}

	trimmed := trimTempDeltaState(event)

	if trimmed == event {
		t.Errorf("expected trimTempDeltaState to return a new event copy when stripping temp keys, got original pointer")
	}
	if _, exists := event.Actions.StateDelta["temp:k1"]; !exists {
		t.Errorf("expected temp:k1 to be preserved on input event, but it was removed: %v", event.Actions.StateDelta)
	}
	if _, exists := trimmed.Actions.StateDelta["temp:k1"]; exists {
		t.Errorf("expected temp:k1 to be stripped from trimmed event copy, but it still exists: %v", trimmed.Actions.StateDelta)
	}
	if trimmed.Actions.StateDelta["sk"] != "v2" {
		t.Errorf("expected non-temp key sk on trimmed event, got: %v", trimmed.Actions.StateDelta)
	}
}

func TestSetupReplay_InitializesWithoutExternalNetwork(t *testing.T) {
	t.Setenv("UPDATE_REPLAYS", "")
	opts, teardown, err := setupReplay(t, "Test_vertexaiService_Create_full_key.replay")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(teardown)
	dialAttempts := make(chan struct{}, 1)
	opts = append(opts, option.WithGRPCDialOption(grpc.WithContextDialer(func(context.Context, string) (net.Conn, error) {
		select {
		case dialAttempts <- struct{}{}:
		default:
		}
		return nil, errors.New("network disabled during replay")
	})))
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	client, err := newVertexAiClient(ctx, Location, ProjectID, EngineID, opts...)
	if err != nil {
		t.Fatalf("replay client must initialize without a network connection: %v", err)
	}
	t.Cleanup(func() { _ = client.Close() })

	conn := client.rpcClient.Connection()
	conn.Connect()
	for state := conn.GetState(); state != connectivity.Shutdown && state != connectivity.Ready; state = conn.GetState() {
		select {
		case <-dialAttempts:
			t.Fatal("replay client attempted a network connection")
		default:
		}
		if !conn.WaitForStateChange(ctx, state) {
			t.Fatal("replay connection did not settle before the deadline")
		}
	}
	select {
	case <-dialAttempts:
		t.Fatal("replay client attempted a network connection")
	default:
	}
}
