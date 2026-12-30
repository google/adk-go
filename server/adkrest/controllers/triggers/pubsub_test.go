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
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/mux"

	"google.golang.org/adk/v2/agent"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest/controllers/triggers"
	"google.golang.org/adk/v2/server/adkrest/internal/fakes"
	"google.golang.org/adk/v2/server/adkrest/internal/models"

	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

var defaultTriggerConfig = triggers.TriggerConfig{
	MaxConcurrentRuns: 10,
	MaxRetries:        3,
	BaseDelay:         1 * time.Millisecond,
	MaxDelay:          5 * time.Millisecond,
}

func TestPubSubTriggerHandler(t *testing.T) {
	tests := []struct {
		name               string
		mockAgentResults   []error
		expectedCode       int
		expectedRunCount   int
		requestAttributes  map[string]string
		expectedAttributes map[string]string
		requestData        string
	}{
		{
			name:             "Success_Immediate",
			mockAgentResults: nil,
			expectedCode:     http.StatusOK,
			expectedRunCount: 1,
			requestData:      "Hello agent",
		},
		{
			name:             "ResourceExhaustedRetry",
			mockAgentResults: []error{fmt.Errorf("429 ResourceExhausted"), fmt.Errorf("429 ResourceExhausted")},
			expectedCode:     http.StatusOK,
			expectedRunCount: 3,
			requestData:      "Hello agent",
		},
		{
			name:               "With_Attributes",
			mockAgentResults:   nil,
			expectedCode:       http.StatusOK,
			expectedRunCount:   1,
			requestAttributes:  map[string]string{"key1": "val1", "key2": "val2"},
			expectedAttributes: map[string]string{"key1": "val1", "key2": "val2"},
			requestData:        "Hello agent",
		},
		{
			name:             "Empty Data",
			mockAgentResults: nil,
			expectedCode:     http.StatusBadRequest,
			expectedRunCount: 0,
			requestData:      "",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			mockAgentRunCount := 0
			testAgent := createMockAgent(t, tc.mockAgentResults, &mockAgentRunCount, tc.expectedAttributes)

			apiController := setupTest(t, testAgent)

			reqObj := models.PubSubTriggerRequest{
				Message: models.PubSubMessage{
					Data:       []byte(base64.StdEncoding.EncodeToString([]byte(tc.requestData))),
					Attributes: tc.requestAttributes,
				},
				Subscription: "test-sub",
			}
			reqBytes, err := json.Marshal(reqObj)
			if err != nil {
				t.Fatalf("marshal request: %v", err)
			}

			req, err := http.NewRequest(http.MethodPost, "/apps/test-agent/triggers/pubsub", bytes.NewBuffer(reqBytes))
			if err != nil {
				t.Fatalf("new request: %v", err)
			}
			req = mux.SetURLVars(req, map[string]string{"app_name": "test-agent"})
			rr := httptest.NewRecorder()

			apiController.PubSubTriggerHandler(rr, req)

			if rr.Code != tc.expectedCode {
				t.Errorf("expected status %d, got %d. Body: %s", tc.expectedCode, rr.Code, rr.Body.String())
			}

			if mockAgentRunCount != tc.expectedRunCount {
				t.Errorf("expected %d run attempts, got %d", tc.expectedRunCount, mockAgentRunCount)
			}
		})
	}
}

func setupTest(t *testing.T, a agent.Agent) *triggers.PubSubController {
	t.Helper()
	sessionService := &fakes.FakeSessionService{Sessions: make(map[fakes.SessionKey]fakes.TestSession)}
	agentLoader := agent.NewSingleLoader(a)
	return triggers.NewPubSubController(sessionService, agentLoader, nil, nil, runner.PluginConfig{}, defaultTriggerConfig)
}

func createMockAgent(t *testing.T, results []error, runCount *int, expectedAttributes map[string]string) agent.Agent {
	t.Helper()
	testAgent, err := agent.New(agent.Config{
		Name: "test-agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				*runCount++

				userContent := ctx.UserContent()
				if len(expectedAttributes) > 0 {
					if userContent == nil || len(userContent.Parts) == 0 {
						t.Errorf("expected user content but got none")
					} else {
						var msgMap map[string]any
						err := json.Unmarshal([]byte(userContent.Parts[0].Text), &msgMap)
						if err != nil {
							t.Errorf("failed to unmarshal message content: %v", err)
						} else {
							gotAttrs, ok := msgMap["attributes"].(map[string]any)
							if !ok {
								t.Errorf("expected attributes map, got %T", msgMap["attributes"])
							} else {
								for k, v := range expectedAttributes {
									if gotAttrs[k] != v {
										t.Errorf("expected attribute %s=%s, got %s", k, v, gotAttrs[k])
									}
								}
							}
						}
					}
				}

				if *runCount <= len(results) {
					err := results[*runCount-1]
					if err != nil {
						yield(nil, err)
						return
					}
				}
				yield(&session.Event{ID: "success-event"}, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New failed: %v", err)
	}
	return testAgent
}

// failingSummarizer stands in for a summarizer outage.
type failingSummarizer struct{}

func (failingSummarizer) SummarizeEvents(context.Context, []*session.Event) (compaction.SummarizeResult, error) {
	return compaction.SummarizeResult{}, errors.New("summarizer unavailable")
}

// TestPubSubTriggerSurvivesACompactionFailure pins that a compaction failure
// does not fail a delivery the agent already handled.
//
// Compaction is bookkeeping that runs after the agent has answered and after
// its events are persisted. Reporting it as a failed delivery makes Pub/Sub
// push read the 500 as a NACK, so the message is redelivered and the agent
// runs again, repeating work that already succeeded.
func TestPubSubTriggerSurvivesACompactionFailure(t *testing.T) {
	runCount := 0
	testAgent := createMockAgent(t, nil, &runCount, nil)
	sessionService := &fakes.FakeSessionService{Sessions: make(map[fakes.SessionKey]fakes.TestSession)}

	apiController, err := triggers.NewPubSubControllerWithConfig(triggers.ControllerConfig{
		SessionService: sessionService,
		AgentLoader:    agent.NewSingleLoader(testAgent),
		TriggerConfig:  defaultTriggerConfig,
		Compaction: &compaction.Config{
			CompactionInterval: 1,
			Summarizer:         failingSummarizer{},
		},
	})
	if err != nil {
		t.Fatalf("NewPubSubControllerWithConfig() error = %v", err)
	}

	reqObj := models.PubSubTriggerRequest{
		Message:      models.PubSubMessage{Data: []byte(base64.StdEncoding.EncodeToString([]byte("Hello agent")))},
		Subscription: "test-sub",
	}
	reqBytes, err := json.Marshal(reqObj)
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}
	req, err := http.NewRequest(http.MethodPost, "/apps/test-agent/triggers/pubsub", bytes.NewBuffer(reqBytes))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req = mux.SetURLVars(req, map[string]string{"app_name": "test-agent"})
	rr := httptest.NewRecorder()

	apiController.PubSubTriggerHandler(rr, req)

	if rr.Code != http.StatusOK {
		t.Errorf("status = %d, want %d: the agent answered, so the delivery succeeded. Body: %s",
			rr.Code, http.StatusOK, rr.Body.String())
	}
	if runCount != 1 {
		t.Errorf("agent ran %d times, want 1: a NACKed delivery is retried and repeats work already done", runCount)
	}
}

// countingSummarizer records that compaction actually reached the summarizer.
type countingSummarizer struct {
	mu    sync.Mutex
	calls int
}

func (c *countingSummarizer) SummarizeEvents(context.Context, []*session.Event) (compaction.SummarizeResult, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.calls++
	return compaction.SummarizeResult{Content: genai.NewContentFromText("a summary", genai.RoleModel)}, nil
}

func (c *countingSummarizer) count() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.calls
}

// TestPubSubTriggerActuallyRunsCompaction pins that the config this surface
// accepts reaches a runner and does something.
//
// The existing tests on this surface assert that a compaction failure is
// tolerated, which a surface that never runs compaction at all satisfies just
// as well. Deleting the line that puts Compaction into the runner
// config left the whole suite green. Counting summarizer calls is the
// difference between "compaction ran and its failure was tolerated" and
// "compaction never ran".
func TestPubSubTriggerActuallyRunsCompaction(t *testing.T) {
	testAgent := createMockAgent(t, nil, new(0), nil)
	sessionService := &fakes.FakeSessionService{Sessions: make(map[fakes.SessionKey]fakes.TestSession)}
	summarizer := &countingSummarizer{}

	apiController, err := triggers.NewPubSubControllerWithConfig(triggers.ControllerConfig{
		SessionService: sessionService,
		AgentLoader:    agent.NewSingleLoader(testAgent),
		TriggerConfig:  defaultTriggerConfig,
		Compaction: &compaction.Config{
			CompactionInterval: 1,
			Summarizer:         summarizer,
		},
	})
	if err != nil {
		t.Fatalf("NewPubSubControllerWithConfig() error = %v", err)
	}

	reqObj := models.PubSubTriggerRequest{
		Message:      models.PubSubMessage{Data: []byte(base64.StdEncoding.EncodeToString([]byte("Hello agent")))},
		Subscription: "test-sub",
	}
	reqBytes, err := json.Marshal(reqObj)
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}
	req, err := http.NewRequest(http.MethodPost, "/apps/test-agent/triggers/pubsub", bytes.NewBuffer(reqBytes))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req = mux.SetURLVars(req, map[string]string{"app_name": "test-agent"})
	rr := httptest.NewRecorder()
	apiController.PubSubTriggerHandler(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rr.Code)
	}
	if got := summarizer.count(); got == 0 {
		t.Error("the summarizer was never called, so this surface accepts a compaction config and does nothing with it")
	}
}

func buildPubSubRequest(t *testing.T, data string) *http.Request {
	t.Helper()
	reqObj := models.PubSubTriggerRequest{
		Message:      models.PubSubMessage{Data: []byte(base64.StdEncoding.EncodeToString([]byte(data)))},
		Subscription: "test-sub",
	}
	reqBytes, err := json.Marshal(reqObj)
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}
	req, err := http.NewRequest(http.MethodPost, "/apps/test-agent/triggers/pubsub", bytes.NewBuffer(reqBytes))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	return mux.SetURLVars(req, map[string]string{"app_name": "test-agent"})
}

// TestPubSubTriggerHandler_EnforcesMaxConcurrentRuns is a behavioral test: with
// MaxConcurrentRuns=N, firing N+1 concurrent requests at a blocking agent must
// leave exactly N runs in flight (the extra request waits on the semaphore).
// Before the fix the semaphore was nil and all N+1 ran at once.
func TestPubSubTriggerHandler_EnforcesMaxConcurrentRuns(t *testing.T) {
	const limit = 2
	started := make(chan struct{}, limit+1)
	release := make(chan struct{})
	blockingAgent, err := agent.New(agent.Config{
		Name: "test-agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				started <- struct{}{}
				<-release
				yield(&session.Event{ID: "success-event"}, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New: %v", err)
	}

	cfg := defaultTriggerConfig
	cfg.MaxConcurrentRuns = limit
	sessionService := &fakes.FakeSessionService{Sessions: make(map[fakes.SessionKey]fakes.TestSession)}
	ctrl := triggers.NewPubSubController(sessionService, agent.NewSingleLoader(blockingAgent), nil, nil, runner.PluginConfig{}, cfg)

	var wg sync.WaitGroup
	for range limit + 1 {
		wg.Go(func() {
			ctrl.PubSubTriggerHandler(httptest.NewRecorder(), buildPubSubRequest(t, "hello"))
		})
	}

	for i := range limit {
		select {
		case <-started:
		case <-time.After(2 * time.Second):
			t.Fatalf("only %d of %d runs started", i, limit)
		}
	}
	// The (limit+1)th request must be blocked on the semaphore, not running.
	select {
	case <-started:
		t.Fatalf("a run beyond MaxConcurrentRuns=%d started; limit not enforced", limit)
	case <-time.After(250 * time.Millisecond):
	}
	close(release)
	wg.Wait()
}

// TestPubSubTriggerHandler_ZeroMaxConcurrentRunsIsUnlimited guards the edge case
// from review: MaxConcurrentRuns<=0 must mean "no limit" (nil semaphore), not a
// zero-capacity channel that would block every request forever.
func TestPubSubTriggerHandler_ZeroMaxConcurrentRunsIsUnlimited(t *testing.T) {
	testAgent := createMockAgent(t, nil, new(0), nil)
	cfg := defaultTriggerConfig
	cfg.MaxConcurrentRuns = 0
	sessionService := &fakes.FakeSessionService{Sessions: make(map[fakes.SessionKey]fakes.TestSession)}
	ctrl := triggers.NewPubSubController(sessionService, agent.NewSingleLoader(testAgent), nil, nil, runner.PluginConfig{}, cfg)

	rr := httptest.NewRecorder()
	done := make(chan struct{})
	go func() {
		ctrl.PubSubTriggerHandler(rr, buildPubSubRequest(t, "hello"))
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("handler blocked with MaxConcurrentRuns=0; must be treated as no limit")
	}
	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rr.Code)
	}
}

// deadlineRecorder sends the write deadlines a handler sets to deadlines and
// passes them on to the underlying connection.
type deadlineRecorder struct {
	http.ResponseWriter
	deadlines chan<- time.Time
}

func (r deadlineRecorder) SetWriteDeadline(t time.Time) error {
	r.deadlines <- t
	return http.NewResponseController(r.ResponseWriter).SetWriteDeadline(t)
}

// TestTriggerHandlers_OutlastServerWriteTimeout checks that a delivery is
// acknowledged when the agent works for longer than the http.Server's
// WriteTimeout. That deadline used to stay in force, so the run completed, the
// sender saw EOF instead of a 200, and a sender that retries ran it again.
func TestTriggerHandlers_OutlastServerWriteTimeout(t *testing.T) {
	const writeTimeout = 50 * time.Millisecond
	slowAgent, err := agent.New(agent.Config{
		Name: "test-agent",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				time.Sleep(2 * writeTimeout)
				yield(&session.Event{ID: "success-event"}, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	loader := agent.NewSingleLoader(slowAgent)
	newSessions := func() session.Service {
		return &fakes.FakeSessionService{Sessions: make(map[fakes.SessionKey]fakes.TestSession)}
	}

	tests := []struct {
		name    string
		handler http.HandlerFunc
		request *http.Request
	}{
		{
			name:    "pubsub",
			handler: triggers.NewPubSubController(newSessions(), loader, nil, nil, runner.PluginConfig{}, defaultTriggerConfig).PubSubTriggerHandler,
			request: buildPubSubRequest(t, "hello"),
		},
		{
			name:    "eventarc",
			handler: triggers.NewEventarcController(newSessions(), loader, nil, nil, runner.PluginConfig{}, defaultTriggerConfig).EventarcTriggerHandler,
			request: buildEventarcRequest(t, "hello"),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			router := mux.NewRouter()
			router.HandleFunc("/apps/{app_name}/triggers/{source}", tt.handler)
			deadlines := make(chan time.Time, 10)
			srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				router.ServeHTTP(deadlineRecorder{w, deadlines}, r)
			}))
			srv.Config.WriteTimeout = writeTimeout
			srv.Start()
			defer srv.Close()

			tt.request.URL.Scheme = "http"
			tt.request.URL.Host = srv.Listener.Addr().String()
			resp, err := http.DefaultClient.Do(tt.request)
			if err != nil {
				t.Fatalf("delivery was not answered: %v", err)
			}
			defer func() { _ = resp.Body.Close() }()
			if resp.StatusCode != http.StatusOK {
				t.Errorf("status = %d, want %d", resp.StatusCode, http.StatusOK)
			}
			if d := <-deadlines; !d.IsZero() {
				t.Errorf("write deadline = %v, want zero (no deadline)", d)
			}
		})
	}
}

func TestPubSubTriggerHandler_CancelDuringBackoff(t *testing.T) {
	throttled := make(chan struct{}, 1)
	runCount := 0
	throttledAgent, err := agent.New(agent.Config{
		Name: "test-agent",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				runCount++
				throttled <- struct{}{}
				yield(nil, fmt.Errorf("429 ResourceExhausted"))
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	sessionService := &fakes.FakeSessionService{Sessions: make(map[fakes.SessionKey]fakes.TestSession)}
	ctrl := triggers.NewPubSubController(sessionService, agent.NewSingleLoader(throttledAgent), nil, nil, runner.PluginConfig{}, triggers.TriggerConfig{
		MaxConcurrentRuns: 1,
		MaxRetries:        3,
		BaseDelay:         time.Minute,
		MaxDelay:          time.Minute,
	})

	req := buildPubSubRequest(t, "hello")
	ctx, cancel := context.WithCancel(req.Context())
	defer cancel()
	req = req.WithContext(ctx)
	rr := httptest.NewRecorder()
	done := make(chan struct{})
	go func() {
		defer close(done)
		ctrl.PubSubTriggerHandler(rr, req)
	}()

	// Cancel once the handler is waiting out the backoff, as when the
	// client goes away during it.
	<-throttled
	time.Sleep(50 * time.Millisecond)
	cancel()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("handler still waiting out the backoff after its request was cancelled")
	}
	if rr.Code != http.StatusInternalServerError {
		t.Errorf("status = %d, want %d so the message is not acknowledged", rr.Code, http.StatusInternalServerError)
	}
	if runCount != 1 {
		t.Errorf("run attempts = %d, want 1", runCount)
	}
}
