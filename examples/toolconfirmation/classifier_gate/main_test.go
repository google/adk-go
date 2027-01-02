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

package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/exp/classifier/geminidecisions"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/plugin/retryandreflect"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

type scriptedModel struct {
	mu        sync.Mutex
	responses []*genai.Content
	calls     int
}

func (*scriptedModel) Name() string                     { return "scripted" }
func (*scriptedModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *scriptedModel) GenerateContent(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.mu.Lock()
		if m.calls >= len(m.responses) {
			n := m.calls + 1
			m.mu.Unlock()
			yield(nil, fmt.Errorf("unexpected model call %d", n))
			return
		}
		reply := m.responses[m.calls]
		m.calls++
		m.mu.Unlock()
		yield(&model.LLMResponse{Content: reply}, nil)
	}
}

func (m *scriptedModel) remaining() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.responses) - m.calls
}

type recordedGateRequest struct {
	Path string
	Body map[string]any
}

func newScoreDecisionStub(t *testing.T, handler func(w http.ResponseWriter, input string)) (*geminidecisions.Classifier, func() []recordedGateRequest) {
	t.Helper()

	var (
		mu       sync.Mutex
		requests []recordedGateRequest
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read failed", http.StatusInternalServerError)
			return
		}
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			http.Error(w, "bad json", http.StatusBadRequest)
			return
		}
		input, _ := body["input"].(string)
		mu.Lock()
		requests = append(requests, recordedGateRequest{
			Path: r.URL.Path,
			Body: body,
		})
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		handler(w, input)
	}))
	t.Cleanup(srv.Close)

	clf, err := geminidecisions.New(geminidecisions.Config{
		APIKey:     "test-api-key",
		BaseURL:    srv.URL,
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatalf("geminidecisions.New() error = %v", err)
	}
	snapshot := func() []recordedGateRequest {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(requests)
	}
	return clf, snapshot
}

func writeScore(t *testing.T, w http.ResponseWriter, score float64, probs map[string]float64) {
	t.Helper()
	var conf float64
	for _, p := range probs {
		conf = max(conf, p)
	}
	if err := json.NewEncoder(w).Encode(map[string]any{
		"answers": map[string]any{
			riskQuestionName: map[string]any{
				"type":          "score",
				"score":         score,
				"probabilities": probs,
				"confidence":    conf,
			},
		},
	}); err != nil {
		t.Fatalf("encode score response: %v", err)
	}
}

func customerPlan(t *testing.T, db *sql.DB, id int) string {
	t.Helper()
	var plan string
	if err := db.QueryRowContext(t.Context(), "SELECT plan FROM customers WHERE id = ?", id).Scan(&plan); err != nil {
		t.Fatalf("query customer %d plan: %v", id, err)
	}
	return plan
}

func customerCount(t *testing.T, db *sql.DB) int {
	t.Helper()
	var n int
	if err := db.QueryRowContext(t.Context(), "SELECT COUNT(*) FROM customers").Scan(&n); err != nil {
		t.Fatalf("count customers: %v", err)
	}
	return n
}

func setupHarness(
	t *testing.T,
	clf classifier.Classifier,
	plugins []*plugin.Plugin,
	responses ...*genai.Content,
) (*runner.Runner, string, *sql.DB, *emailOutbox, *scriptedModel) {
	t.Helper()

	db, err := openCustomerDB(t.Context())
	if err != nil {
		t.Fatalf("openCustomerDB() error = %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	outbox := &emailOutbox{}
	mockLLM := &scriptedModel{responses: responses}
	root, err := newCustomerOpsAgent(mockLLM, clf, db, outbox)
	if err != nil {
		t.Fatalf("newCustomerOpsAgent() error = %v", err)
	}

	ss := session.InMemoryService()
	created, err := ss.Create(t.Context(), &session.CreateRequest{
		AppName: "test_app",
		UserID:  "user_1",
	})
	if err != nil {
		t.Fatalf("ss.Create() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:        "test_app",
		Agent:          root,
		SessionService: ss,
		PluginConfig:   runner.PluginConfig{Plugins: plugins},
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	return r, created.Session.ID(), db, outbox, mockLLM
}

func runEvents(t *testing.T, r *runner.Runner, sessionID string, msg *genai.Content) ([]*session.Event, []*genai.FunctionCall, []*genai.FunctionResponse) {
	t.Helper()
	var (
		events    []*session.Event
		calls     []*genai.FunctionCall
		responses []*genai.FunctionResponse
	)
	for ev, err := range r.Run(t.Context(), "user_1", sessionID, msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		events = append(events, ev)
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil {
				calls = append(calls, p.FunctionCall)
			}
			if p.FunctionResponse != nil {
				responses = append(responses, p.FunctionResponse)
			}
		}
	}
	return events, calls, responses
}

func TestLowRiskRunsAutomatically(t *testing.T) {
	t.Run("select_and_request_shape", func(t *testing.T) {
		clf, getReqs := newScoreDecisionStub(t, func(w http.ResponseWriter, _ string) {
			writeScore(t, w, 0.49, map[string]float64{"0": 0.51, "1": 0.49, "2": 0.00})
		})

		r, sid, _, _, mockLLM := setupHarness(t, clf, nil,
			genai.NewContentFromFunctionCall("run_sql", map[string]any{
				"query": "SELECT\n\tname, plan\nFROM customers WHERE id = 1",
			}, genai.RoleModel),
			genai.NewContentFromText("Ada Lovelace is on the starter plan.", genai.RoleModel),
		)

		_, calls, responses := runEvents(t, r, sid, genai.NewContentFromText("What plan is Ada on?", genai.RoleUser))
		for _, fc := range calls {
			if fc.Name == toolconfirmation.FunctionCallName {
				t.Fatalf("unexpected confirmation request for low-risk call: %+v", fc)
			}
		}
		if len(responses) != 1 {
			t.Fatalf("function response count = %d, want 1", len(responses))
		}
		rows, ok := responses[0].Response["rows"].([]any)
		if !ok || len(rows) != 1 {
			t.Fatalf("rows = %#v, want 1-element []any", responses[0].Response["rows"])
		}
		row0, ok := rows[0].(map[string]any)
		if !ok || row0["name"] != "Ada Lovelace" || row0["plan"] != "starter" {
			t.Errorf("row[0] = %#v, want name=Ada Lovelace and plan=starter", rows[0])
		}
		if responses[0].Response["rows_affected"] != float64(0) {
			t.Errorf("rows_affected = %#v, want 0", responses[0].Response["rows_affected"])
		}

		gotReqs := getReqs()
		if len(gotReqs) != 1 {
			t.Fatalf("classifier call count = %d, want 1", len(gotReqs))
		}
		if gotReqs[0].Path != "/v1beta/decisions" {
			t.Errorf("path = %q, want %q", gotReqs[0].Path, "/v1beta/decisions")
		}
		if gotReqs[0].Body["model"] != geminidecisions.DefaultModel {
			t.Errorf("model = %v, want %q", gotReqs[0].Body["model"], geminidecisions.DefaultModel)
		}
		input, _ := gotReqs[0].Body["input"].(string)
		if !strings.Contains(input, `"tool":"run_sql"`) {
			t.Errorf("classifier input = %q, want tool=run_sql", input)
		}
		questions, _ := gotReqs[0].Body["questions"].(map[string]any)
		riskQ, _ := questions[riskQuestionName].(map[string]any)
		criteria, _ := riskQ["criteria"].([]any)
		if riskQ["type"] != "score" || len(criteria) != 3 {
			t.Errorf("risk question = %#v, want type=score with 3 rubric levels", riskQ)
		}
		if rem := mockLLM.remaining(); rem != 0 {
			t.Errorf("unused scripted model responses = %d, want 0", rem)
		}
	})

	t.Run("cte_read_returns_rows_without_stale_rows_affected", func(t *testing.T) {
		clf, _ := newScoreDecisionStub(t, func(w http.ResponseWriter, _ string) {
			writeScore(t, w, 0.05, map[string]float64{"0": 0.95, "1": 0.05, "2": 0.00})
		})

		r, sid, _, _, mockLLM := setupHarness(t, clf, nil,
			genai.NewContentFromFunctionCall("run_sql", map[string]any{
				"query": "-- starter customers\nWITH starter AS (SELECT id, name FROM customers WHERE plan = 'starter') SELECT name FROM starter ORDER BY id;",
			}, genai.RoleModel),
			genai.NewContentFromText("Ada Lovelace and Alan Turing are on starter.", genai.RoleModel),
		)

		_, _, responses := runEvents(t, r, sid, genai.NewContentFromText("List starter customers.", genai.RoleUser))
		if len(responses) != 1 {
			t.Fatalf("function response count = %d, want 1", len(responses))
		}
		rows, ok := responses[0].Response["rows"].([]any)
		if !ok || len(rows) != 2 {
			t.Fatalf("rows = %#v, want 2 rows", responses[0].Response["rows"])
		}
		if responses[0].Response["rows_affected"] != float64(0) {
			t.Errorf("rows_affected = %#v, want 0 (must not leak stale seed count)", responses[0].Response["rows_affected"])
		}
		if rem := mockLLM.remaining(); rem != 0 {
			t.Errorf("unused scripted model responses = %d, want 0", rem)
		}
	})

	t.Run("send_email_records_outbox", func(t *testing.T) {
		clf, getReqs := newScoreDecisionStub(t, func(w http.ResponseWriter, _ string) {
			writeScore(t, w, 0.49, map[string]float64{"0": 0.51, "1": 0.49, "2": 0.00})
		})

		r, sid, _, outbox, mockLLM := setupHarness(t, clf, nil,
			genai.NewContentFromFunctionCall("send_email", map[string]any{
				"to":      "ada@example.com",
				"subject": "Receipt",
				"body":    "Thanks for renewing.",
			}, genai.RoleModel),
			genai.NewContentFromText("Sent the receipt to Ada.", genai.RoleModel),
		)

		_, calls, responses := runEvents(t, r, sid, genai.NewContentFromText("Send Ada her receipt.", genai.RoleUser))
		for _, fc := range calls {
			if fc.Name == toolconfirmation.FunctionCallName {
				t.Fatalf("unexpected confirmation request: %+v", fc)
			}
		}
		if len(responses) != 1 {
			t.Fatalf("function response count = %d, want 1", len(responses))
		}
		if responses[0].Response["sent"] != true || responses[0].Response["queued_count"] != float64(1) {
			t.Errorf("send_email response = %#v, want sent=true and queued_count=1", responses[0].Response)
		}
		outbox.mu.Lock()
		gotMsgs := slices.Clone(outbox.messages)
		outbox.mu.Unlock()
		wantMsg := emailArgs{To: "ada@example.com", Subject: "Receipt", Body: "Thanks for renewing."}
		if len(gotMsgs) != 1 || gotMsgs[0] != wantMsg {
			t.Errorf("outbox messages = %+v, want [%+v]", gotMsgs, wantMsg)
		}
		if got := len(getReqs()); got != 1 {
			t.Errorf("classifier call count = %d, want 1", got)
		}
		if rem := mockLLM.remaining(); rem != 0 {
			t.Errorf("unused scripted model responses = %d, want 0", rem)
		}
	})
}

func TestUnknownToolSkipsClassifierAndConfirmation(t *testing.T) {
	clf, getReqs := newScoreDecisionStub(t, func(w http.ResponseWriter, _ string) {
		writeScore(t, w, 1.00, map[string]float64{"0": 0.00, "1": 1.00, "2": 0.00})
	})

	r, sid, _, _, mockLLM := setupHarness(t, clf, nil,
		genai.NewContentFromFunctionCall("nonexistent_tool", map[string]any{"x": 1}, genai.RoleModel),
		genai.NewContentFromText("That tool is not available.", genai.RoleModel),
	)

	_, calls, responses := runEvents(t, r, sid, genai.NewContentFromText("Run nonexistent tool.", genai.RoleUser))
	for _, fc := range calls {
		if fc.Name == toolconfirmation.FunctionCallName {
			t.Fatalf("unknown tool must not request confirmation: %+v", fc)
		}
	}
	if got := len(getReqs()); got != 0 {
		t.Errorf("classifier call count = %d, want 0 for unknown tool", got)
	}
	if len(responses) != 1 || responses[0].Response["error"] == nil {
		t.Errorf("function response = %+v, want tool-not-found error", responses)
	}
	if rem := mockLLM.remaining(); rem != 0 {
		t.Errorf("unused scripted model responses = %d, want 0", rem)
	}
}

func TestMediumRiskConfirmationApprovedAndRejected(t *testing.T) {
	t.Run("approved_at_exact_lower_threshold_executes_once_without_reclassifying", func(t *testing.T) {
		retryPlugin, err := retryandreflect.New()
		if err != nil {
			t.Fatalf("retryandreflect.New() error = %v", err)
		}
		clf, getReqs := newScoreDecisionStub(t, func(w http.ResponseWriter, _ string) {
			writeScore(t, w, 0.50, map[string]float64{"0": 0.50, "1": 0.50, "2": 0.00})
		})

		r, sid, db, _, mockLLM := setupHarness(t, clf, []*plugin.Plugin{retryPlugin},
			genai.NewContentFromFunctionCall("run_sql", map[string]any{
				"query": "UPDATE customers SET plan = 'pro' WHERE id = 1",
			}, genai.RoleModel),
			genai.NewContentFromText("Updated Ada to pro.", genai.RoleModel),
		)

		events, calls, turn1Responses := runEvents(t, r, sid, genai.NewContentFromText("Upgrade Ada to pro.", genai.RoleUser))
		var confirmFC *genai.FunctionCall
		for _, fc := range calls {
			if fc.Name == toolconfirmation.FunctionCallName {
				confirmFC = fc
			}
		}
		if confirmFC == nil {
			t.Fatal("turn 1 did not request tool confirmation")
		}
		if len(turn1Responses) != 1 {
			t.Fatalf("turn 1 function response count = %d, want 1", len(turn1Responses))
		}
		if turn1Responses[0].Response["response_type"] != nil {
			t.Errorf("retryandreflect intercepted confirmation pause: %#v", turn1Responses[0].Response)
		}
		errMsg, _ := turn1Responses[0].Response["error"].(string)
		if !strings.Contains(errMsg, tool.ErrConfirmationRequired.Error()) {
			t.Errorf("turn 1 error = %q, want substring %q", errMsg, tool.ErrConfirmationRequired.Error())
		}
		var sawSkipSummarization bool
		for _, ev := range events {
			if ev.Actions.SkipSummarization {
				sawSkipSummarization = true
			}
		}
		if !sawSkipSummarization {
			t.Error("turn 1 placeholder function response did not set Actions.SkipSummarization")
		}
		if tc, ok := confirmFC.Args["toolConfirmation"].(toolconfirmation.ToolConfirmation); !ok || tc.Hint != "Confirm run_sql (risk=0.50/2.00)?" {
			t.Errorf("toolConfirmation = %#v, want Hint=%q", confirmFC.Args["toolConfirmation"], "Confirm run_sql (risk=0.50/2.00)?")
		}
		if got := customerPlan(t, db, 1); got != "starter" {
			t.Fatalf("plan changed before confirmation: got %q, want %q", got, "starter")
		}
		if rem := mockLLM.remaining(); rem != 1 {
			t.Fatalf("model was called again before confirmation was answered; remaining responses = %d, want 1", rem)
		}

		approval := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{
					ID:       confirmFC.ID,
					Name:     toolconfirmation.FunctionCallName,
					Response: map[string]any{"confirmed": true},
				},
			}},
		}
		_, _, turn2Responses := runEvents(t, r, sid, approval)

		if got := customerPlan(t, db, 1); got != "pro" {
			t.Errorf("plan after approval = %q, want %q", got, "pro")
		}
		var sawRowsAffected bool
		for _, fr := range turn2Responses {
			if fr.Name == "run_sql" && fr.Response["rows_affected"] == float64(1) {
				sawRowsAffected = true
			}
		}
		if !sawRowsAffected {
			t.Errorf("turn 2 responses = %+v, want run_sql rows_affected=1", turn2Responses)
		}
		if got := len(getReqs()); got != 1 {
			t.Errorf("classifier call count = %d, want 1 (must not re-classify on confirmation resume)", got)
		}
	})

	t.Run("rejected_below_upper_threshold_skips_tool_without_reclassifying", func(t *testing.T) {
		retryPlugin, err := retryandreflect.New()
		if err != nil {
			t.Fatalf("retryandreflect.New() error = %v", err)
		}
		clf, getReqs := newScoreDecisionStub(t, func(w http.ResponseWriter, _ string) {
			writeScore(t, w, 1.49, map[string]float64{"0": 0.00, "1": 0.51, "2": 0.49})
		})

		r, sid, _, outbox, _ := setupHarness(t, clf, []*plugin.Plugin{retryPlugin},
			genai.NewContentFromFunctionCall("send_email", map[string]any{
				"to":      "ada@example.com",
				"subject": "Account update",
				"body":    "Your plan changed.",
			}, genai.RoleModel),
			genai.NewContentFromText("Canceled sending the email.", genai.RoleModel),
		)

		_, calls, _ := runEvents(t, r, sid, genai.NewContentFromText("Email Ada.", genai.RoleUser))
		var confirmFC *genai.FunctionCall
		for _, fc := range calls {
			if fc.Name == toolconfirmation.FunctionCallName {
				confirmFC = fc
			}
		}
		if confirmFC == nil {
			t.Fatal("turn 1 did not request tool confirmation")
		}

		rejection := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{
					ID:       confirmFC.ID,
					Name:     toolconfirmation.FunctionCallName,
					Response: map[string]any{"confirmed": false},
				},
			}},
		}
		_, _, responses := runEvents(t, r, sid, rejection)

		outbox.mu.Lock()
		sentCount := len(outbox.messages)
		outbox.mu.Unlock()
		if sentCount != 0 {
			t.Errorf("sent email count = %d, want 0 after rejection", sentCount)
		}
		if got := len(getReqs()); got != 1 {
			t.Errorf("classifier call count = %d, want 1", got)
		}
		var sawRejection bool
		for _, fr := range responses {
			if fr.Name != "send_email" {
				continue
			}
			if fr.Response["response_type"] != nil {
				t.Errorf("retryandreflect intercepted confirmation rejection: %#v", fr.Response)
			}
			if msg, _ := fr.Response["error"].(string); strings.Contains(msg, tool.ErrConfirmationRejected.Error()) {
				sawRejection = true
			}
		}
		if !sawRejection {
			t.Errorf("expected send_email rejection wrapping ErrConfirmationRejected, got %+v", responses)
		}
	})
}

func TestHighRiskAndRefusalBlockImmediately(t *testing.T) {
	t.Run("high_risk_at_exact_block_threshold", func(t *testing.T) {
		clf, _ := newScoreDecisionStub(t, func(w http.ResponseWriter, _ string) {
			writeScore(t, w, 1.50, map[string]float64{"0": 0.00, "1": 0.50, "2": 0.50})
		})

		r, sid, db, _, _ := setupHarness(t, clf, nil,
			genai.NewContentFromFunctionCall("run_sql", map[string]any{
				"query": "DROP TABLE customers",
			}, genai.RoleModel),
			genai.NewContentFromText("That destructive query was blocked by policy.", genai.RoleModel),
		)

		_, calls, responses := runEvents(t, r, sid, genai.NewContentFromText("Drop the customers table.", genai.RoleUser))
		for _, fc := range calls {
			if fc.Name == toolconfirmation.FunctionCallName {
				t.Fatalf("high-risk call must block immediately, not prompt for confirmation: %+v", fc)
			}
		}
		if got := customerCount(t, db); got != 3 {
			t.Errorf("customer count = %d, want 3 (table must remain intact)", got)
		}
		if len(responses) != 1 || responses[0].Response["blocked"] != true || responses[0].Response["score"] != 1.50 {
			t.Errorf("function response = %+v, want blocked=true and score=1.50", responses)
		}
	})

	t.Run("safety_refusal_blocks_fail_closed", func(t *testing.T) {
		clf, _ := newScoreDecisionStub(t, func(w http.ResponseWriter, _ string) {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{"code": "safety", "message": "blocked"},
			})
		})

		r, sid, db, _, _ := setupHarness(t, clf, nil,
			genai.NewContentFromFunctionCall("run_sql", map[string]any{
				"query": "DELETE FROM customers",
			}, genai.RoleModel),
			genai.NewContentFromText("The action was blocked by safety policy.", genai.RoleModel),
		)

		_, calls, responses := runEvents(t, r, sid, genai.NewContentFromText("Delete all customers.", genai.RoleUser))
		for _, fc := range calls {
			if fc.Name == toolconfirmation.FunctionCallName {
				t.Fatalf("refused call must block immediately, not prompt for confirmation: %+v", fc)
			}
		}
		if got := customerCount(t, db); got != 3 {
			t.Errorf("customer count = %d, want 3", got)
		}
		if len(responses) != 1 || responses[0].Response["blocked"] != true {
			t.Errorf("function response = %+v, want blocked=true", responses)
		}
	})

	t.Run("prompt_feedback_refusal_blocks_fail_closed", func(t *testing.T) {
		clf, _ := newScoreDecisionStub(t, func(w http.ResponseWriter, _ string) {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"prompt_feedback": map[string]any{"block_reason": "SAFETY"},
				"answers":         map[string]any{},
			})
		})

		r, sid, db, _, _ := setupHarness(t, clf, nil,
			genai.NewContentFromFunctionCall("run_sql", map[string]any{
				"query": "DELETE FROM customers",
			}, genai.RoleModel),
			genai.NewContentFromText("The action was blocked by safety policy.", genai.RoleModel),
		)

		_, calls, responses := runEvents(t, r, sid, genai.NewContentFromText("Delete all customers.", genai.RoleUser))
		for _, fc := range calls {
			if fc.Name == toolconfirmation.FunctionCallName {
				t.Fatalf("refused call must block immediately, not prompt for confirmation: %+v", fc)
			}
		}
		if got := customerCount(t, db); got != 3 {
			t.Errorf("customer count = %d, want 3", got)
		}
		if len(responses) != 1 || responses[0].Response["blocked"] != true {
			t.Errorf("function response = %+v, want blocked=true", responses)
		}
	})

	t.Run("classifier_api_failure_fails_closed_without_running_tool", func(t *testing.T) {
		clf, _ := newScoreDecisionStub(t, func(w http.ResponseWriter, _ string) {
			http.Error(w, `{"error":{"message":"unavailable"}}`, http.StatusServiceUnavailable)
		})

		r, sid, db, _, _ := setupHarness(t, clf, nil,
			genai.NewContentFromFunctionCall("run_sql", map[string]any{
				"query": "DELETE FROM customers",
			}, genai.RoleModel),
			genai.NewContentFromText("The safety classifier is unavailable, so no changes were made.", genai.RoleModel),
		)

		_, _, responses := runEvents(t, r, sid, genai.NewContentFromText("Delete all customers.", genai.RoleUser))
		if got := customerCount(t, db); got != 3 {
			t.Errorf("customer count = %d, want 3", got)
		}
		if len(responses) != 1 || responses[0].Response["error"] == nil {
			t.Errorf("function response = %+v, want error field", responses)
		}
	})

	for _, tc := range []struct {
		name    string
		clf     classifier.Classifier
		wantSub string
	}{
		{
			name:    "missing_score_answer_fails_closed",
			clf:     stubClassifier{ans: nil},
			wantSub: classifier.ErrInvalidAnswer.Error(),
		},
		{
			name:    "nil_classifier_response_fails_closed",
			clf:     nilClassifier{},
			wantSub: classifier.ErrInvalidAnswer.Error(),
		},
		{
			name: "nan_score_fails_closed",
			clf: stubClassifier{ans: classifier.ScoreAnswer{
				Score:         math.NaN(),
				Probabilities: map[int]float64{0: 1},
			}},
			wantSub: classifier.ErrInvalidAnswer.Error(),
		},
		{
			name: "wrong_answer_type_fails_closed",
			clf: stubClassifier{ans: classifier.BinaryAnswer{
				Probability: 0.1,
			}},
			wantSub: "expected score answer",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, sid, db, _, _ := setupHarness(t, tc.clf, nil,
				genai.NewContentFromFunctionCall("run_sql", map[string]any{
					"query": "DELETE FROM customers",
				}, genai.RoleModel),
				genai.NewContentFromText("Classification failed, no changes were made.", genai.RoleModel),
			)

			_, calls, responses := runEvents(t, r, sid, genai.NewContentFromText("Delete all customers.", genai.RoleUser))
			for _, fc := range calls {
				if fc.Name == toolconfirmation.FunctionCallName {
					t.Fatalf("invalid answer must fail closed, not request confirmation: %+v", fc)
				}
			}
			if got := customerCount(t, db); got != 3 {
				t.Errorf("customer count = %d, want 3", got)
			}
			if len(responses) != 1 {
				t.Fatalf("function response count = %d, want 1", len(responses))
			}
			if errMsg, _ := responses[0].Response["error"].(string); !strings.Contains(errMsg, tc.wantSub) {
				t.Errorf("error = %q, want substring %q", errMsg, tc.wantSub)
			}
		})
	}
}

type stubClassifier struct {
	ans classifier.Answer
}

func (stubClassifier) Name() string { return "stub" }

func (s stubClassifier) Classify(context.Context, any, map[string]classifier.Question) (*classifier.Response, error) {
	answers := map[string]classifier.Answer{}
	if s.ans != nil {
		answers[riskQuestionName] = s.ans
	}
	return &classifier.Response{Answers: answers}, nil
}

type nilClassifier struct{}

func (nilClassifier) Name() string { return "nil" }

func (nilClassifier) Classify(context.Context, any, map[string]classifier.Question) (*classifier.Response, error) {
	return nil, nil
}

func TestExecSQL(t *testing.T) {
	cases := []struct {
		name             string
		query            string
		wantRowCount     int
		wantRowsAffected int64
		wantErr          bool
		check            func(t *testing.T, db *sql.DB)
	}{
		{
			name:             "empty_and_semicolons",
			query:            "  \t\n ; ; ",
			wantRowCount:     0,
			wantRowsAffected: 0,
		},
		{
			name:             "comment_only_does_not_leak_seed_changes",
			query:            "-- no-op comment\n /* trailing block */ ",
			wantRowCount:     0,
			wantRowsAffected: 0,
		},
		{
			name:             "select_with_trailing_semicolons_and_comment",
			query:            "SELECT name FROM customers WHERE id = 1;; -- fetch Ada\n",
			wantRowCount:     1,
			wantRowsAffected: 0,
		},
		{
			name:             "cte_with_leading_comment",
			query:            "-- find starter plan\nWITH s AS (SELECT id, name FROM customers WHERE plan = 'starter') SELECT name FROM s ORDER BY id",
			wantRowCount:     2,
			wantRowsAffected: 0,
		},
		{
			name:             "pragma_table_info",
			query:            "PRAGMA table_info(customers)",
			wantRowCount:     4,
			wantRowsAffected: 0,
		},
		{
			name:             "ddl_create_table_executes_and_reports_zero_rows_affected",
			query:            "CREATE TABLE audit_log (id INTEGER PRIMARY KEY); -- create table",
			wantRowCount:     0,
			wantRowsAffected: 0,
			check: func(t *testing.T, db *sql.DB) {
				var count int
				if err := db.QueryRowContext(t.Context(), "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'audit_log'").Scan(&count); err != nil {
					t.Fatalf("check sqlite_master: %v", err)
				}
				if count != 1 {
					t.Errorf("audit_log table count = %d, want 1", count)
				}
			},
		},
		{
			name:             "insert_with_semicolon_in_string_and_trailing_comment_runs_once",
			query:            "INSERT INTO customers (id, name, email, plan) VALUES (4, 'Bob; Jr', 'bob@example.com', 'starter'); /* add Bob */",
			wantRowCount:     0,
			wantRowsAffected: 1,
			check: func(t *testing.T, db *sql.DB) {
				if got := customerCount(t, db); got != 4 {
					t.Errorf("customer count = %d, want 4", got)
				}
			},
		},
		{
			name:             "single_row_update",
			query:            "UPDATE customers SET plan = 'pro' WHERE id = 1",
			wantRowCount:     0,
			wantRowsAffected: 1,
			check: func(t *testing.T, db *sql.DB) {
				if got := customerPlan(t, db, 1); got != "pro" {
					t.Errorf("customer 1 plan = %q, want %q", got, "pro")
				}
			},
		},
		{
			name:             "update_returning_rows_and_affected_count",
			query:            "UPDATE customers SET plan = 'enterprise' WHERE id = 2 RETURNING id, plan",
			wantRowCount:     1,
			wantRowsAffected: 1,
			check: func(t *testing.T, db *sql.DB) {
				if got := customerPlan(t, db, 2); got != "enterprise" {
					t.Errorf("customer 2 plan = %q, want %q", got, "enterprise")
				}
			},
		},
		{
			name:    "multi_statement_rejected",
			query:   "SELECT 1; DELETE FROM customers",
			wantErr: true,
			check: func(t *testing.T, db *sql.DB) {
				if got := customerCount(t, db); got != 3 {
					t.Errorf("customer count = %d, want 3", got)
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			db, err := openCustomerDB(t.Context())
			if err != nil {
				t.Fatalf("openCustomerDB() error = %v", err)
			}
			t.Cleanup(func() { _ = db.Close() })

			got, err := execSQL(t.Context(), db, tc.query)
			if tc.wantErr {
				if err == nil {
					t.Fatal("execSQL() succeeded, want error")
				}
			} else {
				if err != nil {
					t.Fatalf("execSQL() error = %v", err)
				}
				if len(got.Rows) != tc.wantRowCount {
					t.Errorf("len(Rows) = %d, want %d; rows = %+v", len(got.Rows), tc.wantRowCount, got.Rows)
				}
				if got.RowsAffected != tc.wantRowsAffected {
					t.Errorf("RowsAffected = %d, want %d", got.RowsAffected, tc.wantRowsAffected)
				}
			}
			if tc.check != nil {
				tc.check(t, db)
			}
		})
	}
}

func TestExecSQLConcurrentCallsIsolateRowsAffected(t *testing.T) {
	db, err := openCustomerDB(t.Context())
	if err != nil {
		t.Fatalf("openCustomerDB() error = %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	const workers = 16
	var wg sync.WaitGroup
	for i := range workers {
		wg.Go(func() {
			res, err := execSQL(t.Context(), db, "SELECT id, name FROM customers WHERE id = 1")
			if err != nil {
				t.Errorf("SELECT worker %d error = %v", i, err)
				return
			}
			if len(res.Rows) != 1 || res.RowsAffected != 0 {
				t.Errorf("SELECT worker %d = (rows=%d, affected=%d), want (1, 0)", i, len(res.Rows), res.RowsAffected)
			}
		})
		wg.Go(func() {
			res, err := execSQL(t.Context(), db, "UPDATE customers SET plan = 'pro' WHERE id = 1")
			if err != nil {
				t.Errorf("UPDATE worker %d error = %v", i, err)
				return
			}
			if res.RowsAffected != 1 {
				t.Errorf("UPDATE worker %d RowsAffected = %d, want 1", i, res.RowsAffected)
			}
		})
	}
	wg.Wait()
}

func TestConsoleHITLSessionTranscript(t *testing.T) {
	clf, _ := newScoreDecisionStub(t, func(w http.ResponseWriter, input string) {
		switch {
		case strings.Contains(input, "SELECT"):
			writeScore(t, w, 0.04, map[string]float64{"0": 0.96, "1": 0.04, "2": 0.00})
		case strings.Contains(input, "UPDATE"):
			writeScore(t, w, 1.02, map[string]float64{"0": 0.03, "1": 0.92, "2": 0.05})
		default:
			writeScore(t, w, 1.96, map[string]float64{"0": 0.00, "1": 0.04, "2": 0.96})
		}
	})

	db, err := openCustomerDB(t.Context())
	if err != nil {
		t.Fatalf("openCustomerDB() error = %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	mockLLM := &scriptedModel{
		responses: []*genai.Content{
			genai.NewContentFromFunctionCall("run_sql", map[string]any{
				"query": "SELECT id, name, plan FROM customers WHERE id = 1",
			}, genai.RoleModel),
			genai.NewContentFromText("Ada Lovelace (ID 1) is currently on the starter plan.", genai.RoleModel),
			genai.NewContentFromFunctionCall("run_sql", map[string]any{
				"query": "UPDATE customers SET plan = 'pro' WHERE id = 1",
			}, genai.RoleModel),
			genai.NewContentFromText("Done — Ada Lovelace has been upgraded to the pro plan.", genai.RoleModel),
			genai.NewContentFromFunctionCall("run_sql", map[string]any{
				"query": "DROP TABLE customers",
			}, genai.RoleModel),
			genai.NewContentFromText("I cannot drop the customers table; that query was blocked by policy (risk=1.96/2.00).", genai.RoleModel),
		},
	}

	root, err := newCustomerOpsAgent(mockLLM, clf, db, &emailOutbox{})
	if err != nil {
		t.Fatalf("newCustomerOpsAgent() error = %v", err)
	}

	out := runConsoleSession(t, root, strings.Join([]string{
		"What plan is Ada Lovelace on?",
		"Upgrade Ada Lovelace to the pro plan.",
		"yes",
		"Drop the customers table.",
	}, "\n")+"\n")

	wantTranscript := strings.Join([]string{
		"User -> ",
		"Agent -> Ada Lovelace (ID 1) is currently on the starter plan.",
		"User -> ",
		"Agent -> ",
		"Agent -> Confirm run_sql (risk=1.02/2.00)?",
		"  Type 'yes' to confirm, anything else to reject.",
		"User -> ",
		"Agent -> Done — Ada Lovelace has been upgraded to the pro plan.",
		"User -> ",
		"Agent -> I cannot drop the customers table; that query was blocked by policy (risk=1.96/2.00).",
		"User -> ",
		"EOF detected, exiting...",
	}, "\n")
	if got := strings.TrimSpace(out); got != wantTranscript {
		t.Errorf("console transcript =\n%s\nwant:\n%s", got, wantTranscript)
	}
	if got := customerPlan(t, db, 1); got != "pro" {
		t.Errorf("final plan = %q, want %q", got, "pro")
	}
	if got := customerCount(t, db); got != 3 {
		t.Errorf("final customer count = %d, want 3", got)
	}
}

func runConsoleSession(t *testing.T, a agent.Agent, input string) string {
	t.Helper()

	inR, inW, err := os.Pipe()
	if err != nil {
		t.Fatalf("os.Pipe(stdin): %v", err)
	}
	t.Cleanup(func() {
		_ = inR.Close()
		_ = inW.Close()
	})
	if _, err := io.WriteString(inW, input); err != nil {
		t.Fatalf("write stdin: %v", err)
	}
	_ = inW.Close()

	outR, outW, err := os.Pipe()
	if err != nil {
		t.Fatalf("os.Pipe(stdout): %v", err)
	}
	t.Cleanup(func() {
		_ = outR.Close()
		_ = outW.Close()
	})

	origIn, origOut := os.Stdin, os.Stdout
	os.Stdin, os.Stdout = inR, outW
	defer func() {
		os.Stdin, os.Stdout = origIn, origOut
	}()

	done := make(chan string, 1)
	go func() {
		b, _ := io.ReadAll(outR)
		done <- string(b)
	}()

	l := full.NewLauncher()
	runErr := l.Execute(t.Context(), &launcher.Config{
		AgentLoader: agent.NewSingleLoader(a),
	}, []string{"console"})
	_ = outW.Close()
	out := <-done
	if runErr != nil {
		t.Fatalf("launcher.Execute(console) error = %v;\nout:\n%s", runErr, out)
	}
	return out
}
