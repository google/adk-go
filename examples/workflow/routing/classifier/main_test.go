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
	"encoding/json"
	"errors"
	"io"
	"iter"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/exp/classifier/geminidecisions"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

type recordedDecisionRequest struct {
	APIKey string
	Path   string
	Body   map[string]any
}

func newDecisionStub(t *testing.T, handler func(w http.ResponseWriter, body map[string]any)) (*geminidecisions.Classifier, *[]recordedDecisionRequest) {
	t.Helper()

	var (
		mu       sync.Mutex
		recorded []recordedDecisionRequest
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
		mu.Lock()
		recorded = append(recorded, recordedDecisionRequest{
			APIKey: r.Header.Get("x-goog-api-key"),
			Path:   r.URL.Path,
			Body:   body,
		})
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		handler(w, body)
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
	return clf, &recorded
}

func writeDecisionAnswers(t *testing.T, w http.ResponseWriter, dept string, deptProbs map[string]float64, score float64, levelProbs map[string]float64) {
	t.Helper()
	deptConf := deptProbs[dept]
	var scoreConf float64
	for _, p := range levelProbs {
		scoreConf = max(scoreConf, p)
	}
	payload := map[string]any{
		"answers": map[string]any{
			"department": map[string]any{
				"type":          "choice",
				"choice":        dept,
				"probabilities": deptProbs,
				"confidence":    deptConf,
			},
			"urgency": map[string]any{
				"type":          "score",
				"score":         score,
				"probabilities": levelProbs,
				"confidence":    scoreConf,
			},
		},
	}
	if err := json.NewEncoder(w).Encode(payload); err != nil {
		t.Fatalf("encode response: %v", err)
	}
}

func runTriageTurn(t *testing.T, root agent.Agent, prompt string) string {
	t.Helper()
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
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	var finalOutput string
	msg := genai.NewContentFromText(prompt, genai.RoleUser)
	for ev, runErr := range r.Run(t.Context(), "user_1", created.Session.ID(), msg, agent.RunConfig{}) {
		if runErr != nil {
			t.Fatalf("Run() error = %v", runErr)
		}
		if s, ok := ev.Output.(string); ok {
			finalOutput = s
		}
	}
	return finalOutput
}

func TestTriageRoutesAndRequestShape(t *testing.T) {
	cases := []struct {
		name     string
		ticket   string
		respond  func(t *testing.T, w http.ResponseWriter)
		wantText string
	}{
		{
			name:   "billing_standard",
			ticket: "I was charged twice on my March invoice.",
			respond: func(t *testing.T, w http.ResponseWriter) {
				writeDecisionAnswers(t, w,
					"billing",
					map[string]float64{"billing": 0.94, "technical": 0.04, "general": 0.02},
					0.82,
					map[string]float64{"0": 0.20, "1": 0.78, "2": 0.02},
				)
			},
			wantText: "[billing | dept=billing urgency=0.82] I was charged twice on my March invoice.",
		},
		{
			name:   "technical_below_escalation_threshold",
			ticket: "CSV export fails in Safari but works in Chrome.",
			respond: func(t *testing.T, w http.ResponseWriter) {
				writeDecisionAnswers(t, w,
					"technical",
					map[string]float64{"billing": 0.01, "technical": 0.96, "general": 0.03},
					1.49,
					map[string]float64{"0": 0.01, "1": 0.49, "2": 0.50},
				)
			},
			wantText: "[technical | dept=technical urgency=1.49] CSV export fails in Safari but works in Chrome.",
		},
		{
			name:   "general_question",
			ticket: "Do you offer annual billing discounts for nonprofits?",
			respond: func(t *testing.T, w http.ResponseWriter) {
				writeDecisionAnswers(t, w,
					"general",
					map[string]float64{"billing": 0.28, "technical": 0.02, "general": 0.70},
					0.10,
					map[string]float64{"0": 0.90, "1": 0.10, "2": 0.00},
				)
			},
			wantText: "[general | dept=general urgency=0.10] Do you offer annual billing discounts for nonprofits?",
		},
		{
			name:   "escalate_at_exact_threshold",
			ticket: "Production checkout API has returned 503 for 20 minutes.",
			respond: func(t *testing.T, w http.ResponseWriter) {
				writeDecisionAnswers(t, w,
					"technical",
					map[string]float64{"billing": 0.01, "technical": 0.98, "general": 0.01},
					1.50,
					map[string]float64{"0": 0.00, "1": 0.50, "2": 0.50},
				)
			},
			wantText: "[escalate | dept=technical urgency=1.50] Production checkout API has returned 503 for 20 minutes.",
		},
		{
			name:   "safety_blocked_400_routes_to_refused_without_echoing_input",
			ticket: "blocked-payload-marker",
			respond: func(t *testing.T, w http.ResponseWriter) {
				w.WriteHeader(http.StatusBadRequest)
				if err := json.NewEncoder(w).Encode(map[string]any{
					"error": map[string]any{
						"code":    "safety",
						"message": "blocked",
					},
				}); err != nil {
					t.Fatalf("encode block error: %v", err)
				}
			},
			wantText: "[refused] ticket could not be evaluated due to content policy.",
		},
		{
			name:   "prompt_feedback_200_routes_to_refused",
			ticket: "second-blocked-payload-marker",
			respond: func(t *testing.T, w http.ResponseWriter) {
				if err := json.NewEncoder(w).Encode(map[string]any{
					"prompt_feedback": map[string]any{"block_reason": "SAFETY"},
					"answers":         map[string]any{},
				}); err != nil {
					t.Fatalf("encode prompt_feedback: %v", err)
				}
			},
			wantText: "[refused] ticket could not be evaluated due to content policy.",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			clf, recorded := newDecisionStub(t, func(w http.ResponseWriter, _ map[string]any) {
				tc.respond(t, w)
			})

			root, err := newTriageAgent(clf)
			if err != nil {
				t.Fatalf("newTriageAgent() error = %v", err)
			}
			got := runTriageTurn(t, root, tc.ticket)
			if got != tc.wantText {
				t.Errorf("reply = %q, want %q", got, tc.wantText)
			}

			reqs := *recorded
			if len(reqs) != 1 {
				t.Fatalf("Decisions API request count = %d, want 1", len(reqs))
			}
			if reqs[0].APIKey != "test-api-key" {
				t.Errorf("x-goog-api-key = %q, want %q", reqs[0].APIKey, "test-api-key")
			}
			if reqs[0].Path != "/v1beta/decisions" {
				t.Errorf("path = %q, want %q", reqs[0].Path, "/v1beta/decisions")
			}
			if reqs[0].Body["model"] != geminidecisions.DefaultModel {
				t.Errorf("model = %v, want %q", reqs[0].Body["model"], geminidecisions.DefaultModel)
			}
			if reqs[0].Body["input"] != tc.ticket {
				t.Errorf("input = %v, want %q", reqs[0].Body["input"], tc.ticket)
			}
			questions, _ := reqs[0].Body["questions"].(map[string]any)
			if len(questions) != 2 || questions["department"] == nil || questions["urgency"] == nil {
				t.Errorf("questions keys = %v, want department and urgency", questions)
			}
		})
	}
}

func TestSelectSupportRouteEdgeCases(t *testing.T) {
	t.Run("department_only_refusal_routes_to_refused", func(t *testing.T) {
		routes, err := selectSupportRoute(nil, &classifier.Response{
			Answers: map[string]classifier.Answer{
				"department": classifier.RefusalAnswer{},
				"urgency":    classifier.ScoreAnswer{Score: 1.9, Probabilities: map[int]float64{0: 0.1, 2: 0.9}},
			},
		})
		if err != nil {
			t.Fatalf("selectSupportRoute() error = %v", err)
		}
		if len(routes) != 1 || routes[0] != workflow.StringRoute(routeRefused) {
			t.Errorf("routes = %v, want [%v]", routes, workflow.StringRoute(routeRefused))
		}
	})

	t.Run("urgency_only_refusal_routes_to_refused", func(t *testing.T) {
		routes, err := selectSupportRoute(nil, &classifier.Response{
			Answers: map[string]classifier.Answer{
				"department": classifier.ChoiceAnswer{
					Choice:        routeBilling,
					Probabilities: map[string]float64{routeBilling: 1},
				},
				"urgency": classifier.RefusalAnswer{},
			},
		})
		if err != nil {
			t.Fatalf("selectSupportRoute() error = %v", err)
		}
		if len(routes) != 1 || routes[0] != workflow.StringRoute(routeRefused) {
			t.Errorf("routes = %v, want [%v]", routes, workflow.StringRoute(routeRefused))
		}
	})

	t.Run("missing_department_fails", func(t *testing.T) {
		_, err := selectSupportRoute(nil, &classifier.Response{
			Answers: map[string]classifier.Answer{
				"urgency": classifier.ScoreAnswer{Score: 0.5, Probabilities: map[int]float64{0: 0.5, 1: 0.5}},
			},
		})
		if err == nil {
			t.Fatal("selectSupportRoute() succeeded with missing department, want error")
		}
	})

	t.Run("missing_urgency_fails", func(t *testing.T) {
		_, err := selectSupportRoute(nil, &classifier.Response{
			Answers: map[string]classifier.Answer{
				"department": classifier.ChoiceAnswer{Choice: routeBilling, Probabilities: map[string]float64{routeBilling: 1}},
			},
		})
		if err == nil {
			t.Fatal("selectSupportRoute() succeeded with missing urgency, want error")
		}
	})
}

type mapReadonlyState map[string]any

func (m mapReadonlyState) Get(key string) (any, error) {
	v, ok := m[key]
	if !ok {
		return nil, errors.New("missing key")
	}
	return v, nil
}

func (m mapReadonlyState) All() iter.Seq2[string, any] {
	return maps.All(m)
}

func TestReadTriageSummary(t *testing.T) {
	cases := []struct {
		name        string
		state       mapReadonlyState
		wantDept    string
		wantUrgency float64
	}{
		{
			name:        "missing_key",
			state:       mapReadonlyState{},
			wantDept:    "unknown",
			wantUrgency: 0,
		},
		{
			name:        "non_map_value",
			state:       mapReadonlyState{"triage": "invalid"},
			wantDept:    "unknown",
			wantUrgency: 0,
		},
		{
			name: "non_map_inner_entries",
			state: mapReadonlyState{
				"triage": map[string]any{
					"department": "bad",
					"urgency":    "bad",
				},
			},
			wantDept:    "unknown",
			wantUrgency: 0,
		},
		{
			name: "refusal_inner_maps",
			state: mapReadonlyState{
				"triage": map[string]any{
					"department": map[string]any{"type": "refusal"},
					"urgency":    map[string]any{"type": "refusal"},
				},
			},
			wantDept:    "unknown",
			wantUrgency: 0,
		},
		{
			name: "valid_answers",
			state: mapReadonlyState{
				"triage": map[string]any{
					"department": map[string]any{"choice": "billing"},
					"urgency":    map[string]any{"score": 1.25},
				},
			},
			wantDept:    "billing",
			wantUrgency: 1.25,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dept, urgency := readTriageSummary(tc.state)
			if dept != tc.wantDept || urgency != tc.wantUrgency {
				t.Errorf("readTriageSummary() = (%q, %v), want (%q, %v)", dept, urgency, tc.wantDept, tc.wantUrgency)
			}
		})
	}
}

func TestConsoleSessionTranscript(t *testing.T) {
	clf, _ := newDecisionStub(t, func(w http.ResponseWriter, body map[string]any) {
		input, _ := body["input"].(string)
		switch {
		case strings.Contains(input, "charged twice"):
			writeDecisionAnswers(t, w,
				"billing",
				map[string]float64{"billing": 0.96, "technical": 0.02, "general": 0.02},
				0.84,
				map[string]float64{"0": 0.18, "1": 0.80, "2": 0.02},
			)
		case strings.Contains(input, "Safari"):
			writeDecisionAnswers(t, w,
				"technical",
				map[string]float64{"billing": 0.01, "technical": 0.97, "general": 0.02},
				1.05,
				map[string]float64{"0": 0.05, "1": 0.85, "2": 0.10},
			)
		default:
			writeDecisionAnswers(t, w,
				"technical",
				map[string]float64{"billing": 0.01, "technical": 0.98, "general": 0.01},
				1.91,
				map[string]float64{"0": 0.01, "1": 0.07, "2": 0.92},
			)
		}
	})

	root, err := newTriageAgent(clf)
	if err != nil {
		t.Fatalf("newTriageAgent() error = %v", err)
	}

	out := runConsoleWithStdin(t, root, strings.Join([]string{
		"I was charged twice on my March invoice.",
		"CSV export fails in Safari.",
		"Production checkout API has returned 503 for 20 minutes!",
	}, "\n")+"\n")

	wantTranscript := strings.Join([]string{
		"User -> ",
		"Agent -> [billing | dept=billing urgency=0.84] I was charged twice on my March invoice.",
		"User -> ",
		"Agent -> [technical | dept=technical urgency=1.05] CSV export fails in Safari.",
		"User -> ",
		"Agent -> [escalate | dept=technical urgency=1.91] Production checkout API has returned 503 for 20 minutes!",
		"User -> ",
		"EOF detected, exiting...",
	}, "\n")
	if got := strings.TrimSpace(out); got != wantTranscript {
		t.Errorf("console transcript =\n%s\nwant:\n%s", got, wantTranscript)
	}
}

func runConsoleWithStdin(t *testing.T, a agent.Agent, input string) string {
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
