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
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

var (
	fieldsT0 = time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	fieldsT1 = fieldsT0.Add(1 * time.Minute)
	fieldsT2 = fieldsT0.Add(2 * time.Minute)
)

// createFieldsSession creates session sessionID of user "u1" in appName,
// stamped at fieldsT0.
func createFieldsSession(t *testing.T, svc session.Service, appName, sessionID string) session.Session {
	t.Helper()
	ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return fieldsT0 })
	resp, err := svc.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "u1", SessionID: sessionID})
	if err != nil {
		t.Fatalf("Create(%q, %q) error = %v", appName, sessionID, err)
	}
	return resp.Session
}

// getFieldsSession reads session sessionID of user "u1" back from svc.
func getFieldsSession(t *testing.T, svc session.Service, appName, sessionID string) session.Session {
	t.Helper()
	resp, err := svc.Get(t.Context(), &session.GetRequest{AppName: appName, UserID: "u1", SessionID: sessionID})
	if err != nil {
		t.Fatalf("Get(%q, %q) error = %v", appName, sessionID, err)
	}
	return resp.Session
}

// responseFields holds the LLMResponse fields that only the event's own
// columns carry, so a test can compare them without the rest of the event.
type responseFields struct {
	FinishReason            genai.FinishReason
	ModelVersion            string
	AvgLogprobs             float64
	LogprobsResult          *genai.LogprobsResult
	SessionResumptionHandle string
}

func responseFieldsOf(ev *session.Event) responseFields {
	return responseFields{
		FinishReason:            ev.FinishReason,
		ModelVersion:            ev.ModelVersion,
		AvgLogprobs:             ev.AvgLogprobs,
		LogprobsResult:          ev.LogprobsResult,
		SessionResumptionHandle: ev.SessionResumptionHandle,
	}
}

// appendWithResponseFields appends event id to held with every field of
// responseFields set to a non-zero value.
func appendWithResponseFields(t *testing.T, svc session.Service, held session.Session, id string, at time.Time) {
	t.Helper()
	ev := &session.Event{ID: id, InvocationID: "inv1", Author: "model", Timestamp: at}
	ev.FinishReason = genai.FinishReasonStop
	ev.ModelVersion = "gemini-2.5-flash"
	ev.AvgLogprobs = -0.5
	ev.LogprobsResult = &genai.LogprobsResult{
		ChosenCandidates: []*genai.LogprobsResultCandidate{{Token: "hi", LogProbability: -0.25}},
	}
	ev.SessionResumptionHandle = "h1"
	if err := svc.AppendEvent(t.Context(), held, ev); err != nil {
		t.Fatalf("AppendEvent(%q) error = %v", id, err)
	}
}

var wantResponseFields = responseFields{
	FinishReason: genai.FinishReasonStop,
	ModelVersion: "gemini-2.5-flash",
	AvgLogprobs:  -0.5,
	LogprobsResult: &genai.LogprobsResult{
		ChosenCandidates: []*genai.LogprobsResultCandidate{{Token: "hi", LogProbability: -0.25}},
	},
	SessionResumptionHandle: "h1",
}

// The model's finish reason, model version, log probabilities and
// resumption handle are stored with the event and come back from Get.
func TestDatabaseService_AppendEvent_ResponseFieldsRoundTrip(t *testing.T) {
	svc := emptyService(t)
	held := createFieldsSession(t, svc, "app-fields", "s1")
	appendWithResponseFields(t, svc, held, "e1", fieldsT1)

	got := getFieldsSession(t, svc, "app-fields", "s1")

	if got.Events().Len() != 1 {
		t.Fatalf("Get() returned %d events, want 1", got.Events().Len())
	}
	if diff := cmp.Diff(wantResponseFields, responseFieldsOf(got.Events().At(0))); diff != "" {
		t.Errorf("Get() event fields mismatch (-want +got):\n%s", diff)
	}
}

// A row stored before the events table had the response columns reads back
// with those fields empty once AutoMigrate has added the columns, and a new
// append to the same session keeps them.
func TestDatabaseService_AppendEvent_ResponseFieldsAfterMigratingOldTable(t *testing.T) {
	svc := emptyService(t)
	held := createFieldsSession(t, svc, "app-fields-old", "s1")
	appendWithResponseFields(t, svc, held, "e_old", fieldsT1)
	for _, column := range []string{"finish_reason", "model_version", "avg_logprobs", "logprobs_result", "session_resumption_handle"} {
		if err := svc.db.Migrator().DropColumn(&storageEvent{}, column); err != nil {
			t.Fatalf("DropColumn(%q) error = %v", column, err)
		}
	}
	if err := AutoMigrate(svc); err != nil {
		t.Fatalf("AutoMigrate() error = %v", err)
	}
	appendWithResponseFields(t, svc, held, "e_new", fieldsT2)

	got := getFieldsSession(t, svc, "app-fields-old", "s1")

	if got.Events().Len() != 2 {
		t.Fatalf("Get() returned %d events, want 2", got.Events().Len())
	}
	if diff := cmp.Diff(responseFields{}, responseFieldsOf(got.Events().At(0))); diff != "" {
		t.Errorf("Get() fields of the row stored before the migration mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(wantResponseFields, responseFieldsOf(got.Events().At(1))); diff != "" {
		t.Errorf("Get() fields of the row stored after the migration mismatch (-want +got):\n%s", diff)
	}
}
