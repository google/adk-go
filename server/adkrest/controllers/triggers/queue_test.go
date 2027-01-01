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
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest/controllers/triggers"
	"google.golang.org/adk/v2/session"
)

// countingSessionService counts the sessions created through it.
type countingSessionService struct {
	session.Service
	created atomic.Int32
}

func (s *countingSessionService) Create(ctx context.Context, req *session.CreateRequest) (*session.CreateResponse, error) {
	s.created.Add(1)
	return s.Service.Create(ctx, req)
}

// queueTriggers lists the trigger handlers that share the MaxConcurrentRuns
// behavior.
var queueTriggers = []struct {
	name       string
	newHandler func(session.Service, agent.Loader, triggers.TriggerConfig) http.HandlerFunc
	newRequest func(*testing.T, string) *http.Request
}{
	{
		name: "pubsub",
		newHandler: func(s session.Service, l agent.Loader, cfg triggers.TriggerConfig) http.HandlerFunc {
			return triggers.NewPubSubController(s, l, nil, nil, runner.PluginConfig{}, cfg).PubSubTriggerHandler
		},
		newRequest: buildPubSubRequest,
	},
	{
		name: "eventarc",
		newHandler: func(s session.Service, l agent.Loader, cfg triggers.TriggerConfig) http.HandlerFunc {
			return triggers.NewEventarcController(s, l, nil, nil, runner.PluginConfig{}, cfg).EventarcTriggerHandler
		},
		newRequest: buildEventarcRequest,
	},
}

// TestTriggerHandler_CancelWhileQueued covers a client that goes away while its
// request waits for one of the MaxConcurrentRuns slots: the handler must return
// without waiting for a slot, and must not create a session for that request.
func TestTriggerHandler_CancelWhileQueued(t *testing.T) {
	for _, tt := range queueTriggers {
		t.Run(tt.name, func(t *testing.T) {
			started := make(chan struct{}, 2)
			release := make(chan struct{})
			sessions := &countingSessionService{Service: session.InMemoryService()}
			cfg := defaultTriggerConfig
			cfg.MaxConcurrentRuns = 1
			handler := tt.newHandler(sessions, agent.NewSingleLoader(blockingEventarcAgent(t, started, release)), cfg)

			// Take the only slot.
			running := make(chan struct{})
			go func() {
				defer close(running)
				handler(httptest.NewRecorder(), tt.newRequest(t, "running"))
			}()
			select {
			case <-started:
			case <-time.After(5 * time.Second):
				t.Fatal("first run did not start")
			}

			req := tt.newRequest(t, "queued")
			ctx, cancel := context.WithCancel(req.Context())
			defer cancel()
			rr := httptest.NewRecorder()
			queued := make(chan struct{})
			go func() {
				defer close(queued)
				handler(rr, req.WithContext(ctx))
			}()
			// Cancel once the second request is waiting for the slot.
			time.Sleep(50 * time.Millisecond)
			cancel()

			select {
			case <-queued:
			case <-time.After(2 * time.Second):
				t.Error("handler still waiting for a slot after its request was canceled")
			}
			close(release)
			<-running
			<-queued

			if rr.Code != http.StatusInternalServerError {
				t.Errorf("status = %d, want %d so the message is not acknowledged", rr.Code, http.StatusInternalServerError)
			}
			if got := sessions.created.Load(); got != 1 {
				t.Errorf("sessions created = %d, want 1: the canceled request must not create one", got)
			}
		})
	}
}

// TestTriggerHandler_CanceledRequestNeverTakesAFreeSlot covers a slot that is
// free, or frees up, when the request is already canceled. Both are ready at
// once then, so the handler is called repeatedly to cover either being seen
// first. The last request checks that the refused ones gave their slot back.
func TestTriggerHandler_CanceledRequestNeverTakesAFreeSlot(t *testing.T) {
	for _, tt := range queueTriggers {
		t.Run(tt.name, func(t *testing.T) {
			started := make(chan struct{}, 100)
			release := make(chan struct{})
			close(release)
			sessions := &countingSessionService{Service: session.InMemoryService()}
			cfg := defaultTriggerConfig
			cfg.MaxConcurrentRuns = 1
			handler := tt.newHandler(sessions, agent.NewSingleLoader(blockingEventarcAgent(t, started, release)), cfg)

			for range 50 {
				// Derived from the request's context, which holds the app name.
				req := tt.newRequest(t, "canceled")
				ctx, cancel := context.WithCancel(req.Context())
				cancel()
				handler(httptest.NewRecorder(), req.WithContext(ctx))
			}
			if got := sessions.created.Load(); got != 0 {
				t.Errorf("sessions created = %d, want 0", got)
			}

			// Bounded, so a leaked slot fails the test instead of hanging it.
			req := tt.newRequest(t, "live")
			liveCtx, cancelLive := context.WithTimeout(req.Context(), 5*time.Second)
			defer cancelLive()
			rr := httptest.NewRecorder()
			handler(rr, req.WithContext(liveCtx))
			if rr.Code != http.StatusOK {
				t.Errorf("live request status = %d, want %d", rr.Code, http.StatusOK)
			}
		})
	}
}
