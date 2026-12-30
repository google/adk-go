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

package triggers_test

import (
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gorilla/mux"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest/controllers/triggers"
	"google.golang.org/adk/v2/session"
)

// TestTriggerUserIDIsPathSafe checks the user a delivery runs as. Pub/Sub and
// Eventarc name their resources with slashes, which neither a REST session
// path nor the Firestore session service can carry in a user ID. The expected
// values are those of adk-python's _make_trigger_user_id (cli/trigger_routes.py).
func TestTriggerUserIDIsPathSafe(t *testing.T) {
	const pubsubMessage = `"message": {"data": "aGVsbG8="}`
	testCases := []struct {
		name     string
		eventarc bool
		header   map[string]string
		body     string
		want     string
	}{
		{
			name: "pubsub subscription",
			body: `{` + pubsubMessage + `, "subscription": "projects/p/subscriptions/orders-sub"}`,
			want: "projects--p--subscriptions--orders-sub",
		},
		{
			name: "pubsub without a subscription",
			body: `{` + pubsubMessage + `}`,
			want: "pubsub-caller",
		},
		{
			name:     "eventarc source header",
			eventarc: true,
			header:   map[string]string{"ce-type": "google.cloud.storage.object.v1.finalized", "ce-source": "//storage.googleapis.com/projects/_/buckets/my-bucket"},
			body:     `{"name": "a.txt"}`,
			want:     "storage.googleapis.com--projects--_--buckets--my-bucket",
		},
		{
			name:     "eventarc source in a structured event",
			eventarc: true,
			header:   map[string]string{"Content-Type": "application/cloudevents+json"},
			body:     `{"source": "//pubsub.googleapis.com/projects/p/topics/t", "data": {"key": "value"}}`,
			want:     "pubsub.googleapis.com--projects--p--topics--t",
		},
		{
			name:     "eventarc source with spaces and outer slashes",
			eventarc: true,
			header:   map[string]string{"Content-Type": "application/cloudevents+json"},
			body:     `{"source": " /a/b/ ", "data": {"key": "value"}}`,
			want:     "a--b",
		},
		{
			name:     "eventarc source of slashes only",
			eventarc: true,
			header:   map[string]string{"Content-Type": "application/cloudevents+json"},
			body:     `{"source": "/", "data": {"key": "value"}}`,
			want:     "eventarc-caller",
		},
		{
			name:     "eventarc without a source",
			eventarc: true,
			body:     `{"name": "a.txt"}`,
			want:     "eventarc-caller",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var got string
			testAgent, err := agent.New(agent.Config{
				Name: "test-agent",
				Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(func(*session.Event, error) bool) { got = ctx.Session().UserID() }
				},
			})
			if err != nil {
				t.Fatalf("agent.New() error = %v", err)
			}
			sessions, loader := session.InMemoryService(), agent.NewSingleLoader(testAgent)
			handler := triggers.NewPubSubController(sessions, loader, nil, nil, runner.PluginConfig{}, defaultTriggerConfig).PubSubTriggerHandler
			if tc.eventarc {
				handler = triggers.NewEventarcController(sessions, loader, nil, nil, runner.PluginConfig{}, defaultTriggerConfig).EventarcTriggerHandler
			}

			req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(tc.body))
			for k, v := range tc.header {
				req.Header.Set(k, v)
			}
			rr := httptest.NewRecorder()
			handler(rr, mux.SetURLVars(req, map[string]string{"app_name": "test-agent"}))

			if rr.Code != http.StatusOK {
				t.Fatalf("status = %d, want 200; body: %s", rr.Code, rr.Body)
			}
			if got != tc.want {
				t.Errorf("the delivery ran as user %q, want %q", got, tc.want)
			}
		})
	}
}
