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

package classifier_test

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

var triageQuestion = classifier.Choice{
	Instructions: "Route this ticket.",
	Criteria: map[string]any{
		"billing":   "Invoices or refunds",
		"technical": "Bugs",
	},
}

type recordedCall struct {
	Input     any
	Questions map[string]classifier.Question
}

type fixedClassifier struct {
	mu      sync.Mutex
	model   string
	answer  classifier.Answer
	respNil bool
	err     error
	mutateQ bool
	calls   []recordedCall
}

func (f *fixedClassifier) Name() string {
	if f.model == "" {
		return "fixed"
	}
	return f.model
}

func (f *fixedClassifier) Classify(
	_ context.Context,
	input any,
	questions map[string]classifier.Question,
) (*classifier.Response, error) {
	f.mu.Lock()
	snapshot := make(map[string]classifier.Question, len(questions))
	for k, q := range questions {
		if cq, ok := q.(classifier.Choice); ok {
			q = classifier.Choice{Instructions: cq.Instructions, Criteria: maps.Clone(cq.Criteria)}
		}
		snapshot[k] = q
	}
	f.calls = append(f.calls, recordedCall{Input: input, Questions: snapshot})
	f.mu.Unlock()

	if f.mutateQ {
		if cq, ok := questions["route"].(classifier.Choice); ok {
			cq.Criteria["mutated"] = "evil"
		}
	}
	if f.err != nil {
		return nil, f.err
	}
	if f.respNil {
		return nil, nil
	}
	answers := make(map[string]classifier.Answer, len(questions))
	if f.answer != nil {
		for name := range questions {
			answers[name] = f.answer
		}
	}
	return &classifier.Response{
		ModelVersion: f.Name(),
		Answers:      answers,
	}, nil
}

func choiceAnswer(label string) classifier.ChoiceAnswer {
	probs := map[string]float64{"billing": 0.1, "technical": 0.9}
	if label == "billing" {
		probs = map[string]float64{"billing": 0.9, "technical": 0.1}
	}
	return classifier.ChoiceAnswer{
		Choice:        label,
		Probabilities: probs,
	}
}

type capturingSink struct {
	mu     sync.Mutex
	inputs []any
	states []any
}

func newCapturingNode(name, stateKey string) (*workflow.FunctionNode, *capturingSink) {
	sink := &capturingSink{}
	node := workflow.NewFunctionNode(name, func(ctx agent.Context, in any) (any, error) {
		var st any
		if stateKey != "" {
			val, err := ctx.State().Get(stateKey)
			if err != nil {
				return nil, err
			}
			st = val
		}
		sink.mu.Lock()
		sink.inputs = append(sink.inputs, in)
		sink.states = append(sink.states, st)
		sink.mu.Unlock()
		return in, nil
	}, workflow.NodeConfig{})
	return node, sink
}

func runWorkflowViaRunner(
	t *testing.T,
	edges []workflow.Edge,
	msg *genai.Content,
) (session.Service, session.Session, error) {
	t.Helper()
	wfAgent, err := workflowagent.New(workflowagent.Config{
		Name:  "wf",
		Edges: edges,
	})
	if err != nil {
		return nil, nil, err
	}
	ss := session.InMemoryService()
	createResp, err := ss.Create(t.Context(), &session.CreateRequest{
		AppName: "test_app",
		UserID:  "user_1",
	})
	if err != nil {
		t.Fatalf("ss.Create() unexpected error: %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:        "test_app",
		Agent:          wfAgent,
		SessionService: ss,
	})
	if err != nil {
		t.Fatalf("runner.New() unexpected error: %v", err)
	}
	for _, runErr := range r.Run(t.Context(), "user_1", createResp.Session.ID(), msg, agent.RunConfig{}) {
		if runErr != nil {
			return ss, createResp.Session, runErr
		}
	}
	stored, err := ss.Get(t.Context(), &session.GetRequest{
		AppName:   "test_app",
		UserID:    "user_1",
		SessionID: createResp.Session.ID(),
	})
	if err != nil {
		t.Fatalf("ss.Get() unexpected error: %v", err)
	}
	return ss, stored.Session, nil
}

func TestChoiceRoutesToChosenLabelAndPassesInputThrough(t *testing.T) {
	fc := &fixedClassifier{answer: choiceAnswer("technical"), mutateQ: true}
	node, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "triage",
		Classifier: fc,
		Question:   triageQuestion,
	})
	if err != nil {
		t.Fatalf("NewNode() unexpected error: %v", err)
	}
	billingNode, billingSink := newCapturingNode("billing", "")
	techNode, techSink := newCapturingNode("technical", "")

	edges := []workflow.Edge{
		{From: workflow.Start, To: node},
		{From: node, To: billingNode, Route: workflow.StringRoute("billing")},
		{From: node, To: techNode, Route: workflow.StringRoute("technical")},
	}

	// Run twice to verify in-place mutation of questions["route"].Criteria by
	// the classifier on the first call does not leak into the second call.
	for range 2 {
		_, _, err = runWorkflowViaRunner(
			t,
			edges,
			genai.NewContentFromText("The API returns 500", genai.RoleUser),
		)
		if err != nil {
			t.Fatalf("runWorkflowViaRunner() unexpected error: %v", err)
		}
	}

	if len(billingSink.inputs) != 0 {
		t.Errorf("billing received %d inputs, want 0", len(billingSink.inputs))
	}
	if diff := cmp.Diff([]any{"The API returns 500", "The API returns 500"}, techSink.inputs); diff != "" {
		t.Errorf("technical inputs mismatch (-want +got):\n%s", diff)
	}
	if len(fc.calls) != 2 {
		t.Fatalf("classifier call count = %d, want 2", len(fc.calls))
	}
	for i, call := range fc.calls {
		if diff := cmp.Diff(map[string]classifier.Question{"route": triageQuestion}, call.Questions); diff != "" {
			t.Errorf("classifier call[%d] questions mismatch (-want +got):\n%s", i, diff)
		}
	}
}

func TestBinaryRoutesOnThreshold(t *testing.T) {
	customThreshold := 0.6
	cases := []struct {
		name      string
		threshold *float64
		prob      float64
		wantRoute bool
	}{
		{name: "custom_above", threshold: &customThreshold, prob: 0.7, wantRoute: true},
		{name: "custom_equal", threshold: &customThreshold, prob: 0.6, wantRoute: true},
		{name: "custom_below", threshold: &customThreshold, prob: 0.59, wantRoute: false},
		{name: "default_equal_0.5", threshold: nil, prob: 0.5, wantRoute: true},
		{name: "default_below_0.49", threshold: nil, prob: 0.49, wantRoute: false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fc := &fixedClassifier{answer: classifier.BinaryAnswer{Probability: tc.prob}}
			node, err := classifier.NewNode(classifier.NodeConfig{
				Name:       "gate",
				Classifier: fc,
				Question:   classifier.Binary{Instructions: "Is this risky?"},
				Threshold:  tc.threshold,
			})
			if err != nil {
				t.Fatalf("NewNode() unexpected error: %v", err)
			}
			yesNode, yesSink := newCapturingNode("yes", "")
			noNode, noSink := newCapturingNode("no", "")

			edges := []workflow.Edge{
				{From: workflow.Start, To: node},
				{From: node, To: yesNode, Route: workflow.BoolRoute(true)},
				{From: node, To: noNode, Route: workflow.BoolRoute(false)},
			}
			if _, _, err := runWorkflowViaRunner(
				t,
				edges,
				genai.NewContentFromText("check", genai.RoleUser),
			); err != nil {
				t.Fatalf("runWorkflowViaRunner() unexpected error: %v", err)
			}

			if tc.wantRoute {
				if len(yesSink.inputs) != 1 || len(noSink.inputs) != 0 {
					t.Errorf("got yes=%d no=%d, want yes=1 no=0", len(yesSink.inputs), len(noSink.inputs))
				}
			} else {
				if len(yesSink.inputs) != 0 || len(noSink.inputs) != 1 {
					t.Errorf("got yes=%d no=%d, want yes=0 no=1", len(yesSink.inputs), len(noSink.inputs))
				}
			}
		})
	}
}

func TestAnswerKeyStoresAnswerInStateAndLeavesStateUntouchedWhenUnset(t *testing.T) {
	t.Run("stores_choice_and_binary_answers_in_session_state", func(t *testing.T) {
		triageClf := &fixedClassifier{
			answer: &classifier.ChoiceAnswer{
				Choice:        "technical",
				Probabilities: map[string]float64{"billing": 0.1, "technical": 0.9},
				Confidence:    new(0.85),
			},
		}
		triage, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "triage",
			Classifier: triageClf,
			Question:   &triageQuestion,
			AnswerKey:  "triage_answer",
		})
		if err != nil {
			t.Fatalf("NewNode(triage) unexpected error: %v", err)
		}

		urgentClf := &fixedClassifier{
			answer: &classifier.BinaryAnswer{Probability: 0.75},
		}
		urgentQ := classifier.Binary{Instructions: "Is it urgent?"}
		isUrgent, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "is_urgent",
			Classifier: urgentClf,
			Question:   &urgentQ,
			AnswerKey:  "urgency_answer",
		})
		if err != nil {
			t.Fatalf("NewNode(isUrgent) unexpected error: %v", err)
		}

		billingNode, _ := newCapturingNode("billing", "")
		pageNode, pageSink := newCapturingNode("page_oncall", "urgency_answer")
		queueNode, _ := newCapturingNode("eng_queue", "")

		edges := []workflow.Edge{
			{From: workflow.Start, To: triage},
			{From: triage, To: billingNode, Route: workflow.StringRoute("billing")},
			{From: triage, To: isUrgent, Route: workflow.StringRoute("technical")},
			{From: isUrgent, To: pageNode, Route: workflow.BoolRoute(true)},
			{From: isUrgent, To: queueNode, Route: workflow.BoolRoute(false)},
		}

		_, stored, err := runWorkflowViaRunner(
			t,
			edges,
			genai.NewContentFromText("Prod is down", genai.RoleUser),
		)
		if err != nil {
			t.Fatalf("runWorkflowViaRunner() unexpected error: %v", err)
		}

		wantTriageState := map[string]any{
			"type":          "choice",
			"choice":        "technical",
			"probabilities": map[string]any{"billing": 0.1, "technical": 0.9},
			"confidence":    0.85,
		}
		gotTriageState, err := stored.State().Get("triage_answer")
		if err != nil {
			t.Fatalf("State().Get(triage_answer) error: %v", err)
		}
		if diff := cmp.Diff(wantTriageState, gotTriageState); diff != "" {
			t.Errorf("triage_answer mismatch (-want +got):\n%s", diff)
		}

		wantUrgentState := map[string]any{
			"type":        "binary",
			"probability": 0.75,
			"confidence":  nil,
		}
		gotUrgentState, err := stored.State().Get("urgency_answer")
		if err != nil {
			t.Fatalf("State().Get(urgency_answer) error: %v", err)
		}
		if diff := cmp.Diff(wantUrgentState, gotUrgentState); diff != "" {
			t.Errorf("urgency_answer mismatch (-want +got):\n%s", diff)
		}
		// Downstream node observed urgency_answer synchronously via ctx.State().Get.
		if diff := cmp.Diff([]any{wantUrgentState}, pageSink.states); diff != "" {
			t.Errorf("downstream observed state mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("no_answer_key_leaves_state_empty", func(t *testing.T) {
		node, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "triage",
			Classifier: &fixedClassifier{answer: choiceAnswer("billing")},
			Question:   triageQuestion,
		})
		if err != nil {
			t.Fatalf("NewNode() unexpected error: %v", err)
		}
		billingNode, _ := newCapturingNode("billing", "")
		otherNode, _ := newCapturingNode("other", "")

		_, stored, err := runWorkflowViaRunner(
			t,
			[]workflow.Edge{
				{From: workflow.Start, To: node},
				{From: node, To: billingNode, Route: workflow.StringRoute("billing")},
				{From: node, To: otherNode, Route: workflow.Default},
			},
			genai.NewContentFromText("Invoice question", genai.RoleUser),
		)
		if err != nil {
			t.Fatalf("runWorkflowViaRunner() unexpected error: %v", err)
		}
		for k := range stored.State().All() {
			t.Errorf("unexpected key %q written to session state", k)
		}
	})
}

func TestStructInputPassedToClassifierAndForwardedUnchanged(t *testing.T) {
	type ticket struct {
		Subject string    `json:"subject"`
		Opened  time.Time `json:"opened"`
	}
	wantTicket := ticket{
		Subject: "double charge",
		Opened:  time.Date(2026, 1, 2, 0, 0, 0, 0, time.UTC),
	}

	source := workflow.NewFunctionNode("src", func(_ agent.Context, _ any) (ticket, error) {
		return wantTicket, nil
	}, workflow.NodeConfig{})

	fc := &fixedClassifier{answer: choiceAnswer("billing")}
	node, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "triage",
		Classifier: fc,
		Question:   triageQuestion,
	})
	if err != nil {
		t.Fatalf("NewNode() unexpected error: %v", err)
	}
	sinkNode, sink := newCapturingNode("sink", "")

	edges := []workflow.Edge{
		{From: workflow.Start, To: source},
		{From: source, To: node},
		{From: node, To: sinkNode},
	}
	if _, _, err := runWorkflowViaRunner(t, edges, genai.NewContentFromText("go", genai.RoleUser)); err != nil {
		t.Fatalf("runWorkflowViaRunner() unexpected error: %v", err)
	}

	if diff := cmp.Diff(wantTicket, fc.calls[0].Input); diff != "" {
		t.Errorf("classifier input mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]any{wantTicket}, sink.inputs); diff != "" {
		t.Errorf("forwarded output mismatch (-want +got):\n%s", diff)
	}
}

func TestRuntimeErrorsFailWorkflowRun(t *testing.T) {
	t.Run("missing_input_from_predecessor", func(t *testing.T) {
		noOutputSource := workflow.NewFunctionNode("src", func(ctx agent.Context, _ any) (*session.Event, error) {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Routes = []string{"go"}
			return ev, nil
		}, workflow.NodeConfig{})

		node, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "triage",
			Classifier: &fixedClassifier{answer: choiceAnswer("billing")},
			Question:   triageQuestion,
		})
		if err != nil {
			t.Fatalf("NewNode() unexpected error: %v", err)
		}
		sinkNode, _ := newCapturingNode("sink", "")

		_, _, err = runWorkflowViaRunner(
			t,
			[]workflow.Edge{
				{From: workflow.Start, To: noOutputSource},
				{From: noOutputSource, To: node, Route: workflow.StringRoute("go")},
				{From: node, To: sinkNode},
			},
			genai.NewContentFromText("hi", genai.RoleUser),
		)
		if !errors.Is(err, classifier.ErrInvalidInput) {
			t.Fatalf("run error = %v, want errors.Is(ErrInvalidInput)", err)
		}
	})

	t.Run("unusable_classifier_responses", func(t *testing.T) {
		boom := errors.New("upstream failed")
		cases := []struct {
			name       string
			clf        *fixedClassifier
			q          classifier.Question
			wantErr    error
			wantSubstr string
		}{
			{
				name:    "classifier_error",
				clf:     &fixedClassifier{err: boom},
				q:       triageQuestion,
				wantErr: boom,
			},
			{
				name:       "nil_response",
				clf:        &fixedClassifier{respNil: true},
				q:          triageQuestion,
				wantErr:    classifier.ErrInvalidAnswer,
				wantSubstr: "nil response",
			},
			{
				name:       "missing_route_answer",
				clf:        &fixedClassifier{answer: nil},
				q:          triageQuestion,
				wantErr:    classifier.ErrInvalidAnswer,
				wantSubstr: "returned no answer",
			},
			{
				name: "undeclared_choice_label_is_not_echoed",
				clf: &fixedClassifier{answer: classifier.ChoiceAnswer{
					Choice:        "secret-hallucinated-label",
					Probabilities: map[string]float64{"billing": 0.5, "technical": 0.5},
				}},
				q:          triageQuestion,
				wantErr:    classifier.ErrInvalidAnswer,
				wantSubstr: "outside declared criteria",
			},
			{
				name:       "binary_answer_to_choice_question",
				clf:        &fixedClassifier{answer: classifier.BinaryAnswer{Probability: 0.5}},
				q:          triageQuestion,
				wantErr:    classifier.ErrInvalidAnswer,
				wantSubstr: "binary answer to a choice question",
			},
			{
				name: "score_answer_to_choice_question",
				clf: &fixedClassifier{answer: classifier.ScoreAnswer{
					Score:         1.0,
					Probabilities: map[int]float64{0: 0.0, 1: 1.0},
				}},
				q:          triageQuestion,
				wantErr:    classifier.ErrInvalidAnswer,
				wantSubstr: "score answer to a choice question",
			},
			{
				name:       "choice_answer_to_binary_question",
				clf:        &fixedClassifier{answer: choiceAnswer("billing")},
				q:          classifier.Binary{Instructions: "Is it urgent?"},
				wantErr:    classifier.ErrInvalidAnswer,
				wantSubstr: "choice answer to a binary question",
			},
			{
				name: "score_answer_to_binary_question",
				clf: &fixedClassifier{answer: &classifier.ScoreAnswer{
					Score:         1.0,
					Probabilities: map[int]float64{0: 0.0, 1: 1.0},
				}},
				q:          classifier.Binary{Instructions: "Is it urgent?"},
				wantErr:    classifier.ErrInvalidAnswer,
				wantSubstr: "score answer to a binary question",
			},
			{
				name:    "out_of_range_probability_in_answer",
				clf:     &fixedClassifier{answer: classifier.BinaryAnswer{Probability: 1.5}},
				q:       classifier.Binary{Instructions: "Is it urgent?"},
				wantErr: classifier.ErrInvalidAnswer,
			},
			{
				name:       "refusal_answer_to_choice_question",
				clf:        &fixedClassifier{answer: classifier.RefusalAnswer{}},
				q:          triageQuestion,
				wantErr:    classifier.ErrInvalidAnswer,
				wantSubstr: "declined to answer",
			},
			{
				name:       "refusal_pointer_answer_to_binary_question",
				clf:        &fixedClassifier{answer: &classifier.RefusalAnswer{}},
				q:          classifier.Binary{Instructions: "Is it urgent?"},
				wantErr:    classifier.ErrInvalidAnswer,
				wantSubstr: "declined to answer",
			},
			{
				name:    "typed_nil_refusal_answer",
				clf:     &fixedClassifier{answer: (*classifier.RefusalAnswer)(nil)},
				q:       triageQuestion,
				wantErr: classifier.ErrInvalidAnswer,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				node, err := classifier.NewNode(classifier.NodeConfig{
					Name:       "triage",
					Classifier: tc.clf,
					Question:   tc.q,
				})
				if err != nil {
					t.Fatalf("NewNode() unexpected error: %v", err)
				}
				sinkNode, _ := newCapturingNode("sink", "")
				_, _, err = runWorkflowViaRunner(
					t,
					[]workflow.Edge{
						{From: workflow.Start, To: node},
						{From: node, To: sinkNode},
					},
					genai.NewContentFromText("ticket", genai.RoleUser),
				)
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("run error = %v, want errors.Is(%v)", err, tc.wantErr)
				}
				if tc.wantSubstr != "" && !strings.Contains(err.Error(), tc.wantSubstr) {
					t.Errorf("run error = %q, want substring %q", err.Error(), tc.wantSubstr)
				}
				if strings.Contains(err.Error(), "secret-hallucinated-label") {
					t.Errorf("error echoed raw undeclared label: %v", err)
				}
			})
		}
	})

	t.Run("refusal_does_not_write_answer_key", func(t *testing.T) {
		node, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "triage",
			Classifier: &fixedClassifier{answer: classifier.RefusalAnswer{}},
			Question:   triageQuestion,
			AnswerKey:  "ans",
		})
		if err != nil {
			t.Fatalf("NewNode() unexpected error: %v", err)
		}
		sinkNode, sink := newCapturingNode("sink", "ans")
		ss, sess, err := runWorkflowViaRunner(
			t,
			[]workflow.Edge{
				{From: workflow.Start, To: node},
				{From: node, To: sinkNode},
			},
			genai.NewContentFromText("ticket", genai.RoleUser),
		)
		if !errors.Is(err, classifier.ErrInvalidAnswer) {
			t.Fatalf("run error = %v, want ErrInvalidAnswer", err)
		}
		if len(sink.inputs) != 0 {
			t.Errorf("sink received %d inputs, want 0", len(sink.inputs))
		}
		stored, getErr := ss.Get(t.Context(), &session.GetRequest{
			AppName:   "test_app",
			UserID:    "user_1",
			SessionID: sess.ID(),
		})
		if getErr != nil {
			t.Fatalf("ss.Get() unexpected error: %v", getErr)
		}
		if _, exists := stored.Session.State().Get("ans"); exists == nil {
			t.Errorf("session state unexpectedly contains AnswerKey \"ans\" after refusal")
		}
	})

	t.Run("zero_and_nil_node_and_nil_context", func(t *testing.T) {
		var zero classifier.Node
		for _, err := range zero.Run(nil, "x") {
			if !errors.Is(err, classifier.ErrInvalidNodeConfig) {
				t.Fatalf("zero Node.Run() error = %v, want ErrInvalidNodeConfig", err)
			}
		}
		var nilNode *classifier.Node
		for _, err := range nilNode.Run(nil, "x") {
			if !errors.Is(err, classifier.ErrInvalidNodeConfig) {
				t.Fatalf("nil (*Node).Run() error = %v, want ErrInvalidNodeConfig", err)
			}
		}
		if _, err := nilNode.ValidateInput("x"); !errors.Is(err, classifier.ErrInvalidNodeConfig) {
			t.Fatalf("nil (*Node).ValidateInput() error = %v, want ErrInvalidNodeConfig", err)
		}
		if _, err := zero.ValidateInput("x"); !errors.Is(err, classifier.ErrInvalidNodeConfig) {
			t.Fatalf("zero Node.ValidateInput() error = %v, want ErrInvalidNodeConfig", err)
		}

		node, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "triage",
			Classifier: &fixedClassifier{answer: choiceAnswer("billing")},
			Question:   triageQuestion,
		})
		if err != nil {
			t.Fatalf("NewNode() unexpected error: %v", err)
		}
		for _, runErr := range node.Run(nil, "x") {
			if runErr == nil || !strings.Contains(runErr.Error(), "nil context") {
				t.Fatalf("Node.Run(nil) error = %v, want nil context error", runErr)
			}
		}
		for _, runErr := range node.Run(agent.Promote(nil), 42) {
			if !errors.Is(runErr, classifier.ErrInvalidInput) || !errors.Is(runErr, workflow.ErrInputValidation) {
				t.Fatalf("Node.Run(42) error = %v, want ErrInvalidInput + ErrInputValidation", runErr)
			}
		}
	})

	t.Run("input_validation_errors_not_retried_under_default_retry_config", func(t *testing.T) {
		fc := &fixedClassifier{answer: choiceAnswer("billing")}
		badSource := workflow.NewFunctionNode("src", func(_ agent.Context, _ any) (int, error) {
			return 42, nil
		}, workflow.NodeConfig{})
		node, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "triage",
			Classifier: fc,
			Question:   triageQuestion,
			NodeConfig: workflow.NodeConfig{RetryConfig: workflow.DefaultRetryConfig()},
		})
		if err != nil {
			t.Fatalf("NewNode() unexpected error: %v", err)
		}
		sinkNode, _ := newCapturingNode("sink", "")
		_, _, err = runWorkflowViaRunner(
			t,
			[]workflow.Edge{
				{From: workflow.Start, To: badSource},
				{From: badSource, To: node},
				{From: node, To: sinkNode},
			},
			genai.NewContentFromText("go", genai.RoleUser),
		)
		if !errors.Is(err, workflow.ErrInputValidation) || !errors.Is(err, classifier.ErrInvalidInput) {
			t.Fatalf("run error = %v, want ErrInputValidation + ErrInvalidInput", err)
		}
		if len(fc.calls) != 0 {
			t.Errorf("classifier calls = %d, want 0", len(fc.calls))
		}
	})

	// A classifier rejecting the input or the question fails identically on
	// every attempt, so Run marks those errors as input validation failures;
	// other classifier errors keep the retry behavior (adk-python retries all).
	t.Run("deterministic_classifier_errors_not_retried_under_default_retry_config", func(t *testing.T) {
		transient := errors.New("upstream failed")
		cases := []struct {
			name      string
			clfErr    error
			wantCalls int
			wantInput bool // errors.Is(err, workflow.ErrInputValidation)
		}{
			{name: "invalid_question", clfErr: fmt.Errorf("%w: needs instructions", classifier.ErrInvalidQuestion), wantCalls: 1, wantInput: true},
			{name: "invalid_input", clfErr: fmt.Errorf("%w: non-text part", classifier.ErrInvalidInput), wantCalls: 1, wantInput: true},
			{name: "other_error_still_retried", clfErr: transient, wantCalls: 2},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				retry := workflow.DefaultRetryConfig()
				retry.MaxAttempts = 2
				retry.InitialDelay = 0
				retry.MaxDelay = 0
				fc := &fixedClassifier{err: tc.clfErr}
				node, err := classifier.NewNode(classifier.NodeConfig{
					Name:       "triage",
					Classifier: fc,
					Question:   triageQuestion,
					NodeConfig: workflow.NodeConfig{RetryConfig: retry},
				})
				if err != nil {
					t.Fatalf("NewNode() unexpected error: %v", err)
				}
				sinkNode, _ := newCapturingNode("sink", "")
				_, _, err = runWorkflowViaRunner(
					t,
					[]workflow.Edge{
						{From: workflow.Start, To: node},
						{From: node, To: sinkNode},
					},
					genai.NewContentFromText("ticket", genai.RoleUser),
				)
				if !errors.Is(err, tc.clfErr) {
					t.Fatalf("run error = %v, want errors.Is(%v)", err, tc.clfErr)
				}
				if got := errors.Is(err, workflow.ErrInputValidation); got != tc.wantInput {
					t.Errorf("errors.Is(err, ErrInputValidation) = %t, want %t: %v", got, tc.wantInput, err)
				}
				if tc.wantInput {
					if got := strings.Count(err.Error(), workflow.ErrInputValidation.Error()); got != 1 {
						t.Errorf("run error mentions ErrInputValidation %d times, want 1: %v", got, err)
					}
				}
				if len(fc.calls) != tc.wantCalls {
					t.Errorf("classifier calls = %d, want %d", len(fc.calls), tc.wantCalls)
				}
			})
		}
	})
}

func TestGraphOutgoingEdgeValidation(t *testing.T) {
	makeChoiceNode := func(t *testing.T) *classifier.Node {
		t.Helper()
		criteria := map[string]any{"billing": "Charges", "technical": "Bugs"}
		n, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "triage",
			Classifier: &fixedClassifier{answer: choiceAnswer("billing")},
			Question:   classifier.Choice{Instructions: "Route", Criteria: criteria},
		})
		if err != nil {
			t.Fatalf("NewNode() unexpected error: %v", err)
		}
		// Mutating the caller's map after NewNode must not affect validation.
		criteria["injected"] = "should be ignored"
		return n
	}
	makeBinaryNode := func(t *testing.T) *classifier.Node {
		t.Helper()
		n, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "gate",
			Classifier: &fixedClassifier{answer: classifier.BinaryAnswer{Probability: 1.0}},
			Question:   classifier.Binary{Instructions: "Urgent?"},
		})
		if err != nil {
			t.Fatalf("NewNode() unexpected error: %v", err)
		}
		return n
	}

	a, _ := newCapturingNode("a", "")
	b, _ := newCapturingNode("b", "")

	invalidGraphs := []struct {
		name       string
		edges      func(t *testing.T) []workflow.Edge
		wantSubstr string
	}{
		{
			name: "choice_unknown_string_route",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.StringRoute("biling")},
					{From: n, To: b, Route: workflow.StringRoute("technical")},
				}
			},
			wantSubstr: `never emits: ["biling"]`,
		},
		{
			name: "choice_caller_map_mutation_does_not_leak_route",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.StringRoute("injected")},
					{From: n, To: b, Route: workflow.Default},
				}
			},
			wantSubstr: `never emits: ["injected"]`,
		},
		{
			name: "choice_bool_route_rejected",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.BoolRoute(true)},
					{From: n, To: b, Route: workflow.Default},
				}
			},
			wantSubstr: "never emits: [true]",
		},
		{
			name: "choice_missing_label_without_fallback",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.StringRoute("billing")},
				}
			},
			wantSubstr: `no edge for routes ["technical"]`,
		},
		{
			name: "binary_string_routes_rejected",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeBinaryNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.StringRoute("true")},
					{From: n, To: b, Route: workflow.StringRoute("false")},
				}
			},
			wantSubstr: `never emits: ["false", "true"]`,
		},
		{
			name: "binary_missing_false_route_without_fallback",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeBinaryNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.BoolRoute(true)},
				}
			},
			wantSubstr: "no edge for routes [false]",
		},
		{
			name: "binary_missing_true_route_without_fallback",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeBinaryNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.BoolRoute(false)},
				}
			},
			wantSubstr: "no edge for routes [true]",
		},
		{
			name: "empty_multiroute_rejected",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.MultiRoute[string]{}},
					{From: n, To: b, Route: workflow.Default},
				}
			},
			wantSubstr: "never emits: [[]]",
		},
	}

	for _, tc := range invalidGraphs {
		t.Run("invalid_"+tc.name, func(t *testing.T) {
			_, err := workflow.New("wf", tc.edges(t))
			if !errors.Is(err, classifier.ErrInvalidRoute) {
				t.Fatalf("workflow.New() error = %v, want errors.Is(ErrInvalidRoute)", err)
			}
			if !strings.Contains(err.Error(), tc.wantSubstr) {
				t.Errorf("workflow.New() error = %q, want substring %q", err.Error(), tc.wantSubstr)
			}
		})
	}

	validGraphs := []struct {
		name  string
		edges func(t *testing.T) []workflow.Edge
	}{
		{
			name: "default_route_covers_missing_choice_labels",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.StringRoute("billing")},
					{From: n, To: b, Route: workflow.Default},
				}
			},
		},
		{
			name: "only_default_route_covers_all_labels",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.Default},
				}
			},
		},
		{
			name: "unrouted_edge_covers_missing_choice_labels",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.StringRoute("billing")},
					{From: n, To: b},
				}
			},
		},
		{
			name: "only_unrouted_edge_skips_route_validation",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a},
				}
			},
		},
		{
			name: "terminal_classifier_node_with_no_outgoing_edges",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
				}
			},
		},
		{
			name: "multiroute_string_covers_all_choice_labels",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeChoiceNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.MultiRoute[string]{"billing", "technical"}},
				}
			},
		},
		{
			name: "multiroute_bool_covers_all_binary_routes",
			edges: func(t *testing.T) []workflow.Edge {
				n := makeBinaryNode(t)
				return []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: a, Route: workflow.MultiRoute[bool]{true, false}},
				}
			},
		},
	}

	for _, tc := range validGraphs {
		t.Run("valid_"+tc.name, func(t *testing.T) {
			if _, err := workflow.New("wf", tc.edges(t)); err != nil {
				t.Fatalf("workflow.New() unexpected error: %v", err)
			}
		})
	}

	t.Run("zero_value_node_in_workflow_rejected", func(t *testing.T) {
		zero := &classifier.Node{}
		_, err := workflow.New("wf", []workflow.Edge{
			{From: workflow.Start, To: zero},
			{From: zero, To: a, Route: workflow.StringRoute("billing")},
		})
		if !errors.Is(err, classifier.ErrInvalidNodeConfig) {
			t.Fatalf("workflow.New(zero Node) error = %v, want ErrInvalidNodeConfig", err)
		}
	})
}

func TestNewNodeValidationAndSchemas(t *testing.T) {
	clf := &fixedClassifier{answer: choiceAnswer("billing")}
	thZero := 0.0
	thOne := 1.0
	thValid := 0.8
	thNeg := -0.1
	thOver := 1.1
	thNaN := math.NaN()

	// Boundary Threshold values 0.0 and 1.0 are valid on Binary questions.
	for _, th := range []*float64{&thZero, &thOne} {
		if _, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "gate",
			Classifier: clf,
			Question:   classifier.Binary{},
			Threshold:  th,
		}); err != nil {
			t.Fatalf("NewNode(Threshold=%g) unexpected error: %v", *th, err)
		}
	}

	badConfigs := []struct {
		name       string
		cfg        classifier.NodeConfig
		wantQErr   bool
		wantSubstr string
	}{
		{
			name: "empty_name",
			cfg:  classifier.NodeConfig{Classifier: clf, Question: triageQuestion},
		},
		{
			name: "whitespace_name",
			cfg:  classifier.NodeConfig{Name: "   ", Classifier: clf, Question: triageQuestion},
		},
		{
			name: "nil_classifier",
			cfg:  classifier.NodeConfig{Name: "triage", Question: triageQuestion},
		},
		{
			name:     "nil_question",
			cfg:      classifier.NodeConfig{Name: "triage", Classifier: clf},
			wantQErr: true,
		},
		{
			name: "valid_score_question_rejected_as_score",
			cfg: classifier.NodeConfig{
				Name:       "rate",
				Classifier: clf,
				Question:   classifier.Score{Criteria: []any{"low", "high"}},
			},
			wantQErr:   true,
			wantSubstr: "Score questions cannot select",
		},
		{
			name: "empty_score_question_rejected_as_score",
			cfg: classifier.NodeConfig{
				Name:       "rate",
				Classifier: clf,
				Question:   classifier.Score{},
			},
			wantQErr:   true,
			wantSubstr: "Score questions cannot select",
		},
		{
			name: "score_pointer_question_rejected",
			cfg: classifier.NodeConfig{
				Name:       "rate",
				Classifier: clf,
				Question:   &classifier.Score{Criteria: []any{"low", "high"}},
			},
			wantQErr:   true,
			wantSubstr: "Score questions cannot select",
		},
		{
			name: "threshold_on_choice_rejected",
			cfg: classifier.NodeConfig{
				Name:       "triage",
				Classifier: clf,
				Question:   triageQuestion,
				Threshold:  &thValid,
			},
			wantQErr: true,
		},
		{
			name: "negative_threshold",
			cfg: classifier.NodeConfig{
				Name:       "gate",
				Classifier: clf,
				Question:   classifier.Binary{},
				Threshold:  &thNeg,
			},
		},
		{
			name: "threshold_above_one",
			cfg: classifier.NodeConfig{
				Name:       "gate",
				Classifier: clf,
				Question:   classifier.Binary{},
				Threshold:  &thOver,
			},
		},
		{
			name: "nan_threshold",
			cfg: classifier.NodeConfig{
				Name:       "gate",
				Classifier: clf,
				Question:   classifier.Binary{},
				Threshold:  &thNaN,
			},
		},
		{
			name: "whitespace_answer_key",
			cfg: classifier.NodeConfig{
				Name:       "gate",
				Classifier: clf,
				Question:   classifier.Binary{},
				AnswerKey:  "   ",
			},
		},
		{
			name: "unresolvable_input_schema",
			cfg: classifier.NodeConfig{
				Name:        "gate",
				Classifier:  clf,
				Question:    classifier.Binary{},
				InputSchema: &jsonschema.Schema{Ref: "#/$defs/missing"},
			},
		},
		{
			name: "unresolvable_output_schema",
			cfg: classifier.NodeConfig{
				Name:         "gate",
				Classifier:   clf,
				Question:     classifier.Binary{},
				OutputSchema: &jsonschema.Schema{Ref: "#/$defs/missing"},
			},
		},
	}

	for _, tc := range badConfigs {
		t.Run(tc.name, func(t *testing.T) {
			_, err := classifier.NewNode(tc.cfg)
			if !errors.Is(err, classifier.ErrInvalidNodeConfig) {
				t.Fatalf("NewNode() error = %v, want errors.Is(ErrInvalidNodeConfig)", err)
			}
			if tc.wantQErr && !errors.Is(err, classifier.ErrInvalidQuestion) {
				t.Errorf("NewNode() error = %v, want errors.Is(ErrInvalidQuestion)", err)
			}
			if tc.wantSubstr != "" && !strings.Contains(err.Error(), tc.wantSubstr) {
				t.Errorf("NewNode() error = %q, want substring %q", err.Error(), tc.wantSubstr)
			}
		})
	}

	// Execute InputSchema coercion/validation and genai.Content passthrough.
	objSchema := &jsonschema.Schema{
		Type: "object",
		Properties: map[string]*jsonschema.Schema{
			"ticket": {Type: "string"},
		},
		Required: []string{"ticket"},
	}
	typedClf := &fixedClassifier{answer: choiceAnswer("billing")}
	typedNode, err := classifier.NewNode(classifier.NodeConfig{
		Name:         "typed",
		Description:  "routes objects",
		Classifier:   typedClf,
		Question:     triageQuestion,
		InputSchema:  objSchema,
		OutputSchema: objSchema,
	})
	if err != nil {
		t.Fatalf("NewNode(schemas) unexpected error: %v", err)
	}
	sinkNode, sink := newCapturingNode("sink", "")
	if _, _, err := runWorkflowViaRunner(
		t,
		[]workflow.Edge{
			{From: workflow.Start, To: typedNode},
			{From: typedNode, To: sinkNode},
		},
		genai.NewContentFromText(`{"ticket":"inv-1"}`, genai.RoleUser),
	); err != nil {
		t.Fatalf("runWorkflowViaRunner(schema coercion) error: %v", err)
	}
	if diff := cmp.Diff(map[string]any{"ticket": "inv-1"}, typedClf.calls[0].Input); diff != "" {
		t.Errorf("coerced classifier input mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]any{map[string]any{"ticket": "inv-1"}}, sink.inputs); diff != "" {
		t.Errorf("coerced sink output mismatch (-want +got):\n%s", diff)
	}

	// Direct Run does not apply InputSchema (the engine does, once) but still
	// rejects values that are not classifier input.
	for _, runErr := range typedNode.Run(agent.Promote(nil), 42) {
		if !errors.Is(runErr, workflow.ErrInputValidation) || !errors.Is(runErr, classifier.ErrInvalidInput) {
			t.Fatalf("typedNode.Run(42) error = %v, want ErrInputValidation + ErrInvalidInput", runErr)
		}
	}

	// Predecessor emitting *genai.Content passes *genai.Content to Classifier and forwards it unchanged.
	wantContent := genai.NewContentFromText("multimodal content", genai.RoleUser)
	contentSource := workflow.NewFunctionNode("content_src", func(ctx agent.Context, _ any) (*session.Event, error) {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = wantContent
		return ev, nil
	}, workflow.NodeConfig{})
	contentClf := &fixedClassifier{answer: choiceAnswer("billing")}
	contentNode, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "content_triage",
		Classifier: contentClf,
		Question:   triageQuestion,
	})
	if err != nil {
		t.Fatalf("NewNode() error: %v", err)
	}
	contentSinkNode, contentSink := newCapturingNode("content_sink", "")
	if _, _, err := runWorkflowViaRunner(
		t,
		[]workflow.Edge{
			{From: workflow.Start, To: contentSource},
			{From: contentSource, To: contentNode},
			{From: contentNode, To: contentSinkNode},
		},
		genai.NewContentFromText("seed", genai.RoleUser),
	); err != nil {
		t.Fatalf("runWorkflowViaRunner(content) error: %v", err)
	}
	if diff := cmp.Diff(wantContent, contentClf.calls[0].Input); diff != "" {
		t.Errorf("genai.Content classifier input mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]any{wantContent}, contentSink.inputs); diff != "" {
		t.Errorf("genai.Content sink output mismatch (-want +got):\n%s", diff)
	}
}

// InputSchema coercion JSON-round-trips values into plain maps and slices, so
// the genai check must run on the raw input first and a Content must be
// unwrapped to its text rather than coerced into a Content-shaped map.
func TestInputSchemaDoesNotLaunderGenaiValues(t *testing.T) {
	objSchema := &jsonschema.Schema{
		Type:       "object",
		Properties: map[string]*jsonschema.Schema{"ticket": {Type: "string"}},
		Required:   []string{"ticket"},
	}
	arraySchema := &jsonschema.Schema{Type: "array"}
	stringSchema := &jsonschema.Schema{Type: "string"}
	imagePart := genai.NewPartFromBytes([]byte("png-bytes"), "image/png")
	thoughtPart := &genai.Part{Text: "secret reasoning", Thought: true}
	thoughtImagePart := &genai.Part{Thought: true, InlineData: &genai.Blob{Data: []byte("png-bytes"), MIMEType: "image/png"}}
	jsonTextContent := &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
		thoughtPart,
		{Text: `{"ticket":`, PartMetadata: map[string]any{"source": "ocr"}},
		{Text: `"inv-1"}`, ThoughtSignature: []byte("sig")},
	}}
	leaked := func(err error) bool {
		msg := err.Error()
		return strings.Contains(msg, "secret reasoning") ||
			strings.Contains(msg, "png-bytes") ||
			strings.Contains(msg, base64.StdEncoding.EncodeToString([]byte("png-bytes")))
	}

	newNode := func(t *testing.T, schema *jsonschema.Schema) (*classifier.Node, *fixedClassifier) {
		t.Helper()
		fc := &fixedClassifier{answer: choiceAnswer("billing")}
		node, err := classifier.NewNode(classifier.NodeConfig{
			Name:        "triage",
			Classifier:  fc,
			Question:    triageQuestion,
			InputSchema: schema,
		})
		if err != nil {
			t.Fatalf("NewNode() unexpected error: %v", err)
		}
		return node, fc
	}

	rejected := []struct {
		name   string
		schema *jsonschema.Schema
		input  any
		// schemaErr marks inputs rejected by the schema itself rather than by
		// the classifier input rules, which carry ErrInvalidInput.
		schemaErr bool
		// directRun marks inputs that Run rejects on its own: it re-checks only
		// classifier input rules, not InputSchema, which the engine applies.
		directRun bool
	}{
		{name: "nil_input", schema: objSchema, input: nil, directRun: true},
		{name: "content_history_under_array_schema", schema: arraySchema, input: []*genai.Content{jsonTextContent, {Parts: []*genai.Part{imagePart}}}, directRun: true},
		// A plain object schema would accept the Part's own JSON form.
		{name: "part_under_object_schema", schema: &jsonschema.Schema{Type: "object"}, input: &genai.Part{Text: "secret reasoning", Thought: true}, directRun: true},
		{name: "history_in_map_under_object_schema", schema: objSchema, input: map[string]any{"ticket": "inv-1", "history": []*genai.Content{jsonTextContent}}, directRun: true},
		{name: "content_with_image_under_object_schema", schema: objSchema, input: &genai.Content{Parts: []*genai.Part{{Text: `{"ticket":"inv-1"}`}, imagePart}}},
		{name: "content_with_thought_image_under_object_schema", schema: objSchema, input: &genai.Content{Parts: []*genai.Part{{Text: `{"ticket":"inv-1"}`}, thoughtImagePart}}},
		{name: "content_with_nil_part_under_string_schema", schema: stringSchema, input: genai.Content{Parts: []*genai.Part{nil}}},
		{name: "text_coerced_to_bare_number", schema: &jsonschema.Schema{Type: "integer"}, input: "42"},
		// The thought part is stripped before the schema error can echo the text.
		{name: "content_text_not_matching_schema", schema: objSchema, input: &genai.Content{Parts: []*genai.Part{thoughtPart, {Text: "not json"}}}, schemaErr: true},
	}
	for _, tc := range rejected {
		t.Run("rejects_"+tc.name, func(t *testing.T) {
			node, fc := newNode(t, tc.schema)
			_, err := node.ValidateInput(tc.input)
			if err == nil {
				t.Fatalf("ValidateInput(%T) succeeded, want error", tc.input)
			}
			if !tc.schemaErr && !errors.Is(err, classifier.ErrInvalidInput) {
				t.Errorf("ValidateInput(%T) error = %v, want ErrInvalidInput", tc.input, err)
			}
			if leaked(err) {
				t.Errorf("ValidateInput(%T) error leaked input content: %v", tc.input, err)
			}
			if !tc.directRun {
				return
			}
			yields := 0
			for _, runErr := range node.Run(agent.Promote(nil), tc.input) {
				yields++
				if !errors.Is(runErr, workflow.ErrInputValidation) || !errors.Is(runErr, classifier.ErrInvalidInput) {
					t.Fatalf("Run(%T) error = %v, want ErrInputValidation + ErrInvalidInput", tc.input, runErr)
				}
				if leaked(runErr) {
					t.Errorf("Run(%T) error leaked input content: %v", tc.input, runErr)
				}
				if got := strings.Count(runErr.Error(), workflow.ErrInputValidation.Error()); got != 1 {
					t.Errorf("Run(%T) error mentions ErrInputValidation %d times, want 1: %v", tc.input, got, runErr)
				}
			}
			if yields != 1 {
				t.Errorf("Run(%T) yielded %d times, want 1 error", tc.input, yields)
			}
			if len(fc.calls) != 0 {
				t.Errorf("classifier calls = %d, want 0", len(fc.calls))
			}
		})
	}
	// runWithPredecessor feeds output from a predecessor node into a Node with
	// schema and returns what the classifier and the downstream sink received.
	runWithPredecessor := func(t *testing.T, schema *jsonschema.Schema, output any) (*fixedClassifier, *capturingSink, error) {
		t.Helper()
		source := workflow.NewFunctionNode("src", func(ctx agent.Context, _ any) (*session.Event, error) {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Output = output
			return ev, nil
		}, workflow.NodeConfig{})
		node, fc := newNode(t, schema)
		sinkNode, sink := newCapturingNode("sink", "")
		_, _, err := runWorkflowViaRunner(
			t,
			[]workflow.Edge{
				{From: workflow.Start, To: source},
				{From: source, To: node},
				{From: node, To: sinkNode},
			},
			genai.NewContentFromText("seed", genai.RoleUser),
		)
		return fc, sink, err
	}

	t.Run("content_text_is_unwrapped_and_thoughts_skipped", func(t *testing.T) {
		for _, input := range []any{jsonTextContent, *jsonTextContent} {
			node, _ := newNode(t, objSchema)
			got, err := node.ValidateInput(input)
			if err != nil {
				t.Fatalf("ValidateInput(%T) unexpected error: %v", input, err)
			}
			if diff := cmp.Diff(map[string]any{"ticket": "inv-1"}, got); diff != "" {
				t.Errorf("ValidateInput(%T) mismatch (-want +got):\n%s", input, diff)
			}
			fc, sink, err := runWithPredecessor(t, objSchema, input)
			if err != nil {
				t.Fatalf("run(%T) unexpected error: %v", input, err)
			}
			if len(fc.calls) != 1 {
				t.Fatalf("classifier calls = %d, want 1", len(fc.calls))
			}
			if diff := cmp.Diff(map[string]any{"ticket": "inv-1"}, fc.calls[0].Input); diff != "" {
				t.Errorf("classifier input mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff([]any{map[string]any{"ticket": "inv-1"}}, sink.inputs); diff != "" {
				t.Errorf("sink input mismatch (-want +got):\n%s", diff)
			}
		}
	})

	t.Run("content_text_under_string_schema_stays_text", func(t *testing.T) {
		input := &genai.Content{Parts: []*genai.Part{thoughtPart, {Text: "plain "}, {Text: "ticket"}}}
		fc, _, err := runWithPredecessor(t, stringSchema, input)
		if err != nil {
			t.Fatalf("run unexpected error: %v", err)
		}
		if len(fc.calls) != 1 || fc.calls[0].Input != "plain ticket" {
			t.Errorf("classifier calls = %+v, want one call with input %q", fc.calls, "plain ticket")
		}
		// A thought-only Content unwraps to "", as adk-python's
		// extract_text_from_content returns ''.
		node, _ := newNode(t, stringSchema)
		if got, err := node.ValidateInput(&genai.Content{Parts: []*genai.Part{thoughtPart}}); err != nil || got != "" {
			t.Errorf("ValidateInput(thought-only Content) = %#v, %v; want \"\", nil", got, err)
		}
	})

	t.Run("content_without_schema_is_passed_unchanged", func(t *testing.T) {
		input := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "ticket"}, imagePart}}
		fc, _, err := runWithPredecessor(t, nil, input)
		if err != nil {
			t.Fatalf("run unexpected error: %v", err)
		}
		if len(fc.calls) != 1 || fc.calls[0].Input != input {
			t.Errorf("classifier calls = %+v, want one call with the original *genai.Content", fc.calls)
		}
	})

	t.Run("predecessor_history_under_array_schema_fails_the_run", func(t *testing.T) {
		history := []*genai.Content{jsonTextContent, {Parts: []*genai.Part{imagePart}}}
		fc, sink, err := runWithPredecessor(t, arraySchema, history)
		if !errors.Is(err, workflow.ErrInputValidation) || !errors.Is(err, classifier.ErrInvalidInput) {
			t.Fatalf("run error = %v, want ErrInputValidation + ErrInvalidInput", err)
		}
		if got := strings.Count(err.Error(), workflow.ErrInputValidation.Error()); got != 1 {
			t.Errorf("run error mentions ErrInputValidation %d times, want 1: %v", got, err)
		}
		if len(fc.calls) != 0 || len(sink.inputs) != 0 {
			t.Errorf("classifier calls = %d, sink inputs = %d, want 0 and 0", len(fc.calls), len(sink.inputs))
		}
	})

	// InputSchema is applied once, by the engine. A second pass in Run would
	// JSON-decode the string "42" again and fail it as a bare number.
	t.Run("schema_is_applied_once", func(t *testing.T) {
		anyOf := &jsonschema.Schema{AnyOf: []*jsonschema.Schema{{Type: "string"}, {Type: "number"}}}
		fc, sink, err := runWithPredecessor(t, anyOf, genai.NewContentFromText(`"42"`, genai.RoleUser))
		if err != nil {
			t.Fatalf("run unexpected error: %v", err)
		}
		if len(fc.calls) != 1 || fc.calls[0].Input != "42" {
			t.Errorf("classifier calls = %+v, want one call with the string \"42\"", fc.calls)
		}
		if diff := cmp.Diff([]any{"42"}, sink.inputs); diff != "" {
			t.Errorf("sink input mismatch (-want +got):\n%s", diff)
		}
	})
}

// The default validator would return the same image without a schema.
// Fail on an extra call so the pass-through check can detect it.
type noSchemaChild struct{ *classifier.Node }

func (noSchemaChild) ValidateInput(any) (any, error) {
	return nil, errors.New("unexpected input validation without a schema")
}

func TestNodeInputSchemaAsChild(t *testing.T) {
	type key string
	object := &jsonschema.Schema{
		Type:       "object",
		Properties: map[string]*jsonschema.Schema{"ticket": {Type: "string"}},
		Required:   []string{"ticket"},
	}
	content := &genai.Content{Parts: []*genai.Part{{Thought: true, Text: "hidden"}, {Text: `{"ticket":"billing"}`}}}
	image := &genai.Content{Parts: []*genai.Part{genai.NewPartFromBytes([]byte("png"), "image/png")}}
	stringOrNumber := &jsonschema.Schema{AnyOf: []*jsonschema.Schema{{Type: "string"}, {Type: "number"}}}

	for _, mode := range []string{"parallel", "dynamic"} {
		for _, tc := range []struct {
			name    string
			schema  *jsonschema.Schema
			input   any
			want    any
			wantErr error
		}{
			{"malformed", object, "not json", nil, workflow.ErrInputValidation},
			{"non_text_part", object, image, nil, classifier.ErrInvalidInput},
			{"visible_text", object, content, map[string]any{"ticket": "billing"}, nil},
			{"named_key", object, map[key]any{"ticket": "billing"}, map[string]any{"ticket": "billing"}, nil},
			{"decode_once", stringOrNumber, `"42"`, "42", nil},
			{"no_schema", nil, image, image, nil},
		} {
			t.Run(mode+"/"+tc.name, func(t *testing.T) {
				fc := &fixedClassifier{answer: choiceAnswer("billing")}
				node, err := classifier.NewNode(classifier.NodeConfig{
					Name: "triage", Classifier: fc, Question: triageQuestion, InputSchema: tc.schema,
				})
				if err != nil {
					t.Fatal(err)
				}
				var child workflow.Node = node
				if tc.schema == nil {
					child = noSchemaChild{node}
				}
				var target workflow.Node
				input, want := tc.input, tc.want
				if mode == "parallel" {
					target, err = workflow.NewParallelWorker("each", child, 1, workflow.NodeConfig{})
					if err != nil {
						t.Fatal(err)
					}
					input, want = []any{input}, []any{want}
				} else {
					target = workflow.NewDynamicNode("route", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
						return workflow.RunNode[any](ctx, child, in)
					}, workflow.NodeConfig{})
				}
				src := workflow.NewFunctionNode("src", func(ctx agent.Context, _ any) (*session.Event, error) {
					ev := session.NewEvent(ctx, ctx.InvocationID())
					ev.Output = input
					return ev, nil
				}, workflow.NodeConfig{})
				sinkNode, sink := newCapturingNode("sink", "")
				edges := workflow.Chain(workflow.Start, src, target, sinkNode)
				_, _, err = runWorkflowViaRunner(t, edges, genai.NewContentFromText("seed", genai.RoleUser))
				if tc.wantErr != nil {
					if !errors.Is(err, workflow.ErrInputValidation) || !errors.Is(err, tc.wantErr) {
						t.Errorf("run error = %T, want input validation failure with its cause", err)
					}
					if err != nil && strings.Contains(err.Error(), "not json") {
						t.Error("validation error contains the rejected item")
					}
					if mode == "dynamic" && !errors.Is(err, workflow.ErrNodeFailed) {
						t.Error("validation failure lost ErrNodeFailed")
					}
					if len(fc.calls) != 0 || len(sink.inputs) != 0 {
						t.Errorf("classifier calls = %d, sink calls = %d, want neither to run", len(fc.calls), len(sink.inputs))
					}
					return
				}
				if err != nil {
					t.Fatalf("run failed with %T", err)
				}
				if len(fc.calls) != 1 || !cmp.Equal(fc.calls[0].Input, tc.want) {
					t.Error("classifier did not receive the normalized item once")
				}
				if !cmp.Equal(sink.inputs, []any{want}) {
					t.Error("sink did not receive the normalized output")
				}
			})
		}
	}
}

type funcClassifier struct {
	mu    sync.Mutex
	calls []recordedCall
	fn    func(ctx context.Context, input any, questions map[string]classifier.Question) (*classifier.Response, error)
}

func (*funcClassifier) Name() string { return "func" }

func (f *funcClassifier) Classify(
	ctx context.Context,
	input any,
	questions map[string]classifier.Question,
) (*classifier.Response, error) {
	f.mu.Lock()
	snapshot := make(map[string]classifier.Question, len(questions))
	for k, q := range questions {
		switch v := q.(type) {
		case classifier.Choice:
			q = classifier.Choice{Instructions: v.Instructions, Criteria: maps.Clone(v.Criteria)}
		case classifier.Score:
			q = classifier.Score{Instructions: v.Instructions, Criteria: slices.Clone(v.Criteria)}
		}
		snapshot[k] = q
	}
	f.calls = append(f.calls, recordedCall{Input: input, Questions: snapshot})
	f.mu.Unlock()
	return f.fn(ctx, input, questions)
}

type customTestNodeRoute struct{}

func (customTestNodeRoute) Matches(*session.Event) bool { return false }

func TestMultiQuestionNodeConfigValidation(t *testing.T) {
	clf := &fixedClassifier{answer: choiceAnswer("billing")}
	scoreQ := classifier.Score{Criteria: []any{"low", "high"}}
	staticQs := map[string]classifier.Question{
		"dept":    triageQuestion,
		"urgent":  classifier.Binary{Instructions: "Urgent?"},
		"quality": scoreQ,
	}
	provider := func(agent.ReadonlyContext) (map[string]classifier.Question, error) {
		return staticQs, nil
	}
	routeFn := func(agent.ReadonlyContext, *classifier.Response) ([]workflow.Route, error) {
		return nil, nil
	}
	sr := workflow.StringRoute("a")

	bad := []struct {
		name     string
		cfg      classifier.NodeConfig
		wantQErr bool
		noQErr   bool
	}{
		{
			name:     "no_source_wraps_both",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf},
			wantQErr: true,
		},
		{
			name:   "question_and_questions_only_node_config_err",
			cfg:    classifier.NodeConfig{Name: "n", Classifier: clf, Question: triageQuestion, Questions: staticQs},
			noQErr: true,
		},
		{
			name:   "question_and_empty_questions_only_node_config_err",
			cfg:    classifier.NodeConfig{Name: "n", Classifier: clf, Question: triageQuestion, Questions: map[string]classifier.Question{}},
			noQErr: true,
		},
		{
			name:   "questions_and_provider_only_node_config_err",
			cfg:    classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, QuestionsProvider: provider},
			noQErr: true,
		},
		{
			name: "route_question_and_route_func",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteQuestion: "dept", RouteFunc: routeFn},
		},
		{
			name: "single_question_with_route_question",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Question: triageQuestion, RouteQuestion: "route"},
		},
		{
			name: "single_question_with_route_func",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Question: triageQuestion, RouteFunc: routeFn},
		},
		{
			name:     "empty_questions_map",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf, Questions: map[string]classifier.Question{}},
			wantQErr: true,
		},
		{
			name:     "empty_question_key",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf, Questions: map[string]classifier.Question{"": classifier.Binary{}}},
			wantQErr: true,
		},
		{
			name:     "typed_nil_question_in_map",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf, Questions: map[string]classifier.Question{"q": (*classifier.Binary)(nil)}},
			wantQErr: true,
		},
		{
			name:     "missing_route_question",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteQuestion: "missing"},
			wantQErr: true,
		},
		{
			name:     "untrimmed_route_question",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteQuestion: " dept "},
			wantQErr: true,
		},
		{
			name:     "score_route_question",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteQuestion: "quality"},
			wantQErr: true,
		},
		{
			name: "routes_on_single_question",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Question: triageQuestion, Routes: []workflow.Route{workflow.StringRoute("billing")}},
		},
		{
			name: "routes_on_static_route_question",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteQuestion: "dept", Routes: []workflow.Route{workflow.StringRoute("billing")}},
		},
		{
			name: "routes_on_no_route_provider",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, QuestionsProvider: provider, Routes: []workflow.Route{workflow.StringRoute("a")}},
		},
		{
			name: "empty_non_nil_routes",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteFunc: routeFn, Routes: []workflow.Route{}},
		},
		{
			name: "pointer_string_route_in_routes",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteFunc: routeFn, Routes: []workflow.Route{&sr}},
		},
		{
			name: "multiroute_slice_in_routes_no_panic",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteFunc: routeFn, Routes: []workflow.Route{workflow.MultiRoute[string]{"a"}}},
		},
		{
			name: "nil_route_in_routes",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteFunc: routeFn, Routes: []workflow.Route{nil}},
		},
		{
			name: "default_route_in_routes",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteFunc: routeFn, Routes: []workflow.Route{workflow.Default}},
		},
		{
			name: "custom_route_in_routes",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteFunc: routeFn, Routes: []workflow.Route{customTestNodeRoute{}}},
		},
		{
			name: "cross_kind_collision_int_string",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteFunc: routeFn, Routes: []workflow.Route{workflow.IntRoute(1), workflow.StringRoute("1")}},
		},
		{
			name: "cross_kind_collision_bool_string",
			cfg:  classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteFunc: routeFn, Routes: []workflow.Route{workflow.BoolRoute(true), workflow.StringRoute("true")}},
		},
		{
			name:     "threshold_applicability_before_range_on_route_func",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteFunc: routeFn, Threshold: new(2.0)},
			wantQErr: true,
		},
		{
			name:     "threshold_applicability_before_range_on_no_route",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, Threshold: new(2.0)},
			wantQErr: true,
		},
		{
			name:     "threshold_applicability_before_range_on_static_choice",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf, Questions: staticQs, RouteQuestion: "dept", Threshold: new(2.0)},
			wantQErr: true,
		},
		{
			name:     "threshold_on_no_route_provider",
			cfg:      classifier.NodeConfig{Name: "n", Classifier: clf, QuestionsProvider: provider, Threshold: new(0.5)},
			wantQErr: true,
		},
		{
			name:   "threshold_out_of_range_on_provider_route_question",
			cfg:    classifier.NodeConfig{Name: "n", Classifier: clf, QuestionsProvider: provider, RouteQuestion: "urgent", Threshold: new(math.NaN())},
			noQErr: true,
		},
	}

	for _, tc := range bad {
		t.Run(tc.name, func(t *testing.T) {
			_, err := classifier.NewNode(tc.cfg)
			if !errors.Is(err, classifier.ErrInvalidNodeConfig) {
				t.Fatalf("NewNode() error = %v, want ErrInvalidNodeConfig", err)
			}
			if tc.wantQErr && !errors.Is(err, classifier.ErrInvalidQuestion) {
				t.Errorf("NewNode() error = %v, want ErrInvalidQuestion", err)
			}
			if tc.noQErr && errors.Is(err, classifier.ErrInvalidQuestion) {
				t.Errorf("NewNode() error = %v, must not wrap ErrInvalidQuestion", err)
			}
		})
	}

	t.Run("duplicate_identical_routes_deduplicated_and_threshold_copied", func(t *testing.T) {
		th := 0.8
		if _, err := classifier.NewNode(classifier.NodeConfig{
			Name:          "bin",
			Classifier:    clf,
			Questions:     staticQs,
			RouteQuestion: "urgent",
			Threshold:     &th,
		}); err != nil {
			t.Fatalf("NewNode(binary routeQuestion) unexpected error: %v", err)
		}
		th = 0.1 // mutating caller pointer does not affect node
		if _, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "rf",
			Classifier: clf,
			Questions:  staticQs,
			RouteFunc:  routeFn,
			Routes:     []workflow.Route{workflow.IntRoute(1), workflow.IntRoute(1), workflow.StringRoute("two")},
		}); err != nil {
			t.Fatalf("NewNode(duplicate routes) unexpected error: %v", err)
		}
	})
}

func TestMultiQuestionGraphValidation(t *testing.T) {
	clf := &fixedClassifier{answer: choiceAnswer("billing")}
	staticQs := map[string]classifier.Question{"dept": triageQuestion}
	provider := func(agent.ReadonlyContext) (map[string]classifier.Question, error) { return staticQs, nil }
	routeFn := func(agent.ReadonlyContext, *classifier.Response) ([]workflow.Route, error) { return nil, nil }
	a, _ := newCapturingNode("a", "")
	b, _ := newCapturingNode("b", "")

	noRouteNode, err := classifier.NewNode(classifier.NodeConfig{Name: "nr", Classifier: clf, Questions: staticQs})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: noRouteNode},
		{From: noRouteNode, To: a, Route: workflow.StringRoute("billing")},
		{From: noRouteNode, To: b, Route: workflow.Default},
	}); !errors.Is(err, classifier.ErrInvalidRoute) {
		t.Fatalf("no-route node with routed edge error = %v, want ErrInvalidRoute", err)
	}
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: noRouteNode},
		{From: noRouteNode, To: a},
	}); err != nil {
		t.Fatalf("no-route node with unrouted edge unexpected error: %v", err)
	}

	undeclaredNode, err := classifier.NewNode(classifier.NodeConfig{Name: "ud", Classifier: clf, Questions: staticQs, RouteFunc: routeFn})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: undeclaredNode},
		{From: undeclaredNode, To: a, Route: workflow.StringRoute("x")},
	}); !errors.Is(err, classifier.ErrInvalidRoute) {
		t.Fatalf("undeclared routes without fallback error = %v, want ErrInvalidRoute", err)
	}
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: undeclaredNode},
		{From: undeclaredNode, To: a, Route: workflow.StringRoute("x")},
		{From: undeclaredNode, To: b, Route: workflow.Default},
	}); err != nil {
		t.Fatalf("undeclared routes with Default unexpected error: %v", err)
	}
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: undeclaredNode},
		{From: undeclaredNode, To: a, Route: workflow.StringRoute("x")},
		{From: undeclaredNode, To: b},
	}); err != nil {
		t.Fatalf("undeclared routes with unconditional fallback unexpected error: %v", err)
	}
	c, _ := newCapturingNode("c", "")
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: undeclaredNode},
		{From: undeclaredNode, To: a, Route: workflow.IntRoute(1)},
		{From: undeclaredNode, To: b, Route: workflow.StringRoute("1")},
		{From: undeclaredNode, To: c, Route: workflow.Default},
	}); !errors.Is(err, classifier.ErrInvalidRoute) {
		t.Fatalf("colliding IntRoute/StringRoute with Default error = %v, want ErrInvalidRoute", err)
	}
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: undeclaredNode},
		{From: undeclaredNode, To: a, Route: workflow.BoolRoute(true)},
		{From: undeclaredNode, To: b, Route: workflow.MultiRoute[string]{"true"}},
		{From: undeclaredNode, To: c},
	}); !errors.Is(err, classifier.ErrInvalidRoute) {
		t.Fatalf("colliding BoolRoute/MultiRoute[string] with unconditional fallback error = %v, want ErrInvalidRoute", err)
	}
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: undeclaredNode},
		{From: undeclaredNode, To: a, Route: workflow.IntRoute(1)},
		{From: undeclaredNode, To: b, Route: workflow.IntRoute(1)},
		{From: undeclaredNode, To: c, Route: workflow.Default},
	}); err != nil {
		t.Fatalf("same-kind repeated IntRoute edges unexpected error: %v", err)
	}

	declaredNode, err := classifier.NewNode(classifier.NodeConfig{
		Name:              "decl",
		Classifier:        clf,
		QuestionsProvider: provider,
		RouteQuestion:     "dept",
		Routes:            []workflow.Route{workflow.IntRoute(1), workflow.StringRoute("ok")},
	})
	if err != nil {
		t.Fatal(err)
	}
	// StringRoute("1") does not match IntRoute(1) because edges are keyed by workflowroute.Value.
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: declaredNode},
		{From: declaredNode, To: a, Route: workflow.StringRoute("1")},
		{From: declaredNode, To: b, Route: workflow.StringRoute("ok")},
	}); !errors.Is(err, classifier.ErrInvalidRoute) {
		t.Fatalf("wrong-kind edge error = %v, want ErrInvalidRoute", err)
	}
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: declaredNode},
		{From: declaredNode, To: a, Route: workflow.IntRoute(1)},
	}); !errors.Is(err, classifier.ErrInvalidRoute) || !strings.Contains(err.Error(), `"ok"`) {
		t.Fatalf("missing declared route without fallback error = %v, want ErrInvalidRoute mentioning \"ok\"", err)
	}
	if _, err := workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: declaredNode},
		{From: declaredNode, To: a, Route: workflow.IntRoute(1)},
		{From: declaredNode, To: b, Route: workflow.StringRoute("ok")},
	}); err != nil {
		t.Fatalf("matching kind-keyed edges unexpected error: %v", err)
	}
}

func TestMultiQuestionNodeRuntime(t *testing.T) {
	t.Run("batched_classify_four_answer_types_and_score_clone", func(t *testing.T) {
		levels := []any{"low", "high"}
		scoreQ := classifier.Score{Instructions: "Rate", Criteria: levels}
		fc := &funcClassifier{
			fn: func(_ context.Context, _ any, qs map[string]classifier.Question) (*classifier.Response, error) {
				if sq, ok := qs["score"].(classifier.Score); ok {
					sq.Criteria[0] = "mutated"
				}
				return &classifier.Response{
					Answers: map[string]classifier.Answer{
						"dept":    choiceAnswer("billing"),
						"urgent":  classifier.BinaryAnswer{Probability: 0.9, Confidence: new(0.8)},
						"score":   classifier.ScoreAnswer{Score: 0.5, Probabilities: map[int]float64{0: 0.5, 1: 0.5}},
						"refused": classifier.RefusalAnswer{},
						"extra":   classifier.BinaryAnswer{Probability: 1.0}, // unrequested, omitted
						// "missing" intentionally omitted
					},
				}, nil
			},
		}
		node, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "multi",
			Classifier: fc,
			Questions: map[string]classifier.Question{
				"dept":    triageQuestion,
				"urgent":  classifier.Binary{Instructions: "Urgent?"},
				"score":   scoreQ,
				"refused": classifier.Binary{Instructions: "Blocked?"},
				"missing": classifier.Binary{Instructions: "Optional?"},
			},
			RouteQuestion: "dept",
			AnswerKey:     "all_answers",
		})
		if err != nil {
			t.Fatal(err)
		}
		levels[0] = "caller-mutated"

		billing, billingSink := newCapturingNode("billing", "all_answers")
		tech, _ := newCapturingNode("tech", "")
		edges := []workflow.Edge{
			{From: workflow.Start, To: node},
			{From: node, To: billing, Route: workflow.StringRoute("billing")},
			{From: node, To: tech, Route: workflow.StringRoute("technical")},
		}
		for range 2 {
			if _, _, err := runWorkflowViaRunner(t, edges, genai.NewContentFromText("hi", genai.RoleUser)); err != nil {
				t.Fatalf("runWorkflowViaRunner() error: %v", err)
			}
		}
		if len(fc.calls) != 2 {
			t.Fatalf("classifier calls = %d, want 2 (1 per run)", len(fc.calls))
		}
		for i, call := range fc.calls {
			if got := call.Questions["score"].(classifier.Score).Criteria[0]; got != "low" {
				t.Errorf("call[%d] score.Criteria[0] = %v, want \"low\"", i, got)
			}
		}
		wantState := map[string]any{
			"dept": map[string]any{
				"type":          "choice",
				"choice":        "billing",
				"probabilities": map[string]any{"billing": 0.9, "technical": 0.1},
				"confidence":    nil,
			},
			"urgent": map[string]any{
				"type":        "binary",
				"probability": 0.9,
				"confidence":  0.8,
			},
			"score": map[string]any{
				"type":          "score",
				"score":         0.5,
				"probabilities": map[string]any{"0": 0.5, "1": 0.5},
				"confidence":    nil,
			},
			"refused": map[string]any{"type": "refusal"},
		}
		if diff := cmp.Diff(wantState, billingSink.states[0]); diff != "" {
			t.Errorf("AnswerKey state mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("route_func_snapshot_mutation_dedup_readonly_and_empty", func(t *testing.T) {
		fc := &funcClassifier{
			fn: func(context.Context, any, map[string]classifier.Question) (*classifier.Response, error) {
				return &classifier.Response{
					Answers: map[string]classifier.Answer{
						"dept":    choiceAnswer("billing"),
						"blocked": classifier.RefusalAnswer{},
					},
				}, nil
			},
		}
		var sawRefusal bool
		var wasMutable bool
		node, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "rf",
			Classifier: fc,
			Questions: map[string]classifier.Question{
				"dept":    triageQuestion,
				"blocked": classifier.Binary{},
			},
			AnswerKey: "snap",
			RouteFunc: func(ctx agent.ReadonlyContext, resp *classifier.Response) ([]workflow.Route, error) {
				_, wasMutable = ctx.(agent.Context)
				_, sawRefusal = resp.Answers["blocked"].(classifier.RefusalAnswer)
				// Mutate resp.Answers in place with typed-nil and NaN; snapshot must stay intact.
				ca := resp.Answers["dept"].(classifier.ChoiceAnswer)
				ca.Probabilities["billing"] = math.NaN()
				resp.Answers["dept"] = (*classifier.ChoiceAnswer)(nil)
				return []workflow.Route{workflow.IntRoute(1), workflow.StringRoute("1")}, nil
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		one, oneSink := newCapturingNode("one", "snap")
		def, defSink := newCapturingNode("def", "")
		// Direct check: wire dedup [IntRoute(1), StringRoute("1")] emits ["1"] of length 1.
		// Capture the yielded event directly via a runner event loop using workflow.New.
		var sawRoutes []string
		wfAgent, err := workflowagent.New(workflowagent.Config{
			Name: "wf",
			Edges: []workflow.Edge{
				{From: workflow.Start, To: node},
				{From: node, To: one, Route: workflow.IntRoute(1)},
				{From: node, To: def, Route: workflow.Default},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		ss := session.InMemoryService()
		cr, err := ss.Create(t.Context(), &session.CreateRequest{AppName: "test_app", UserID: "user_1"})
		if err != nil {
			t.Fatal(err)
		}
		rn, err := runner.New(runner.Config{AppName: "test_app", Agent: wfAgent, SessionService: ss})
		if err != nil {
			t.Fatal(err)
		}
		for ev, runErr := range rn.Run(t.Context(), "user_1", cr.Session.ID(), genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
			if runErr != nil {
				t.Fatalf("runner.Run() error: %v", runErr)
			}
			if ev != nil && len(ev.Routes) > 0 {
				sawRoutes = ev.Routes
			}
		}
		if diff := cmp.Diff([]string{"1"}, sawRoutes); diff != "" {
			t.Errorf("ev.Routes mismatch (-want +got):\n%s", diff)
		}
		if wasMutable {
			t.Errorf("RouteFunc context unexpectedly implemented mutable agent.Context")
		}
		if !sawRefusal {
			t.Errorf("RouteFunc did not observe RefusalAnswer")
		}
		if len(oneSink.inputs) != 1 || len(defSink.inputs) != 0 {
			t.Errorf("got one=%d def=%d, want 1 and 0", len(oneSink.inputs), len(defSink.inputs))
		}
		gotSnap := oneSink.states[0].(map[string]any)["dept"].(map[string]any)["probabilities"].(map[string]any)["billing"]
		if gotSnap != 0.9 {
			t.Errorf("snapshot probability = %v, want 0.9", gotSnap)
		}

		// Empty RouteFunc emits nil Routes and hits Default.
		emptyNode, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "empty_rf",
			Classifier: fc,
			Questions:  map[string]classifier.Question{"dept": triageQuestion},
			RouteFunc: func(agent.ReadonlyContext, *classifier.Response) ([]workflow.Route, error) {
				return []workflow.Route{}, nil
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		def2, defSink2 := newCapturingNode("def2", "")
		if _, _, err := runWorkflowViaRunner(t, []workflow.Edge{
			{From: workflow.Start, To: emptyNode},
			{From: emptyNode, To: def2, Route: workflow.Default},
		}, genai.NewContentFromText("hi", genai.RoleUser)); err != nil {
			t.Fatalf("empty RouteFunc error: %v", err)
		}
		if len(defSink2.inputs) != 1 {
			t.Errorf("Default sink count = %d, want 1", len(defSink2.inputs))
		}
	})

	t.Run("route_func_errors_redacted_and_no_state_delta", func(t *testing.T) {
		fc := &fixedClassifier{answer: choiceAnswer("billing")}
		sentinel := errors.New("selector boom")
		sr := workflow.StringRoute("ok")
		cases := []struct {
			name    string
			ret     []workflow.Route
			retErr  error
			wantErr error
		}{
			{name: "callback_error", retErr: sentinel, wantErr: sentinel},
			{name: "pointer_route", ret: []workflow.Route{&sr}, wantErr: classifier.ErrInvalidRoute},
			{name: "multiroute_slice", ret: []workflow.Route{workflow.MultiRoute[string]{"ok"}}, wantErr: classifier.ErrInvalidRoute},
			{name: "undeclared_route_redacted", ret: []workflow.Route{workflow.StringRoute("secret-route-val")}, wantErr: classifier.ErrInvalidRoute},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				node, err := classifier.NewNode(classifier.NodeConfig{
					Name:       "rf",
					Classifier: fc,
					Questions:  map[string]classifier.Question{"dept": triageQuestion},
					Routes:     []workflow.Route{workflow.StringRoute("ok")},
					AnswerKey:  "ans",
					RouteFunc: func(agent.ReadonlyContext, *classifier.Response) ([]workflow.Route, error) {
						return tc.ret, tc.retErr
					},
				})
				if err != nil {
					t.Fatal(err)
				}
				okNode, _ := newCapturingNode("ok", "")
				ss, sess, err := runWorkflowViaRunner(t, []workflow.Edge{
					{From: workflow.Start, To: node},
					{From: node, To: okNode, Route: workflow.StringRoute("ok")},
				}, genai.NewContentFromText("hi", genai.RoleUser))
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("error = %v, want %v", err, tc.wantErr)
				}
				if errors.Is(err, workflow.ErrInputValidation) {
					t.Errorf("error %v must not wrap workflow.ErrInputValidation", err)
				}
				if strings.Contains(err.Error(), "secret-route-val") {
					t.Errorf("error leaked undeclared route: %v", err)
				}
				stored, _ := ss.Get(t.Context(), &session.GetRequest{AppName: "test_app", UserID: "user_1", SessionID: sess.ID()})
				if _, getErr := stored.Session.State().Get("ans"); getErr == nil {
					t.Errorf("StateDelta unexpectedly written on RouteFunc failure")
				}
			})
		}
	})

	t.Run("questions_provider_errors_and_validation", func(t *testing.T) {
		provBoom := errors.New("provider failed")
		retry := workflow.DefaultRetryConfig()
		retry.MaxAttempts = 2
		retry.InitialDelay = 0
		retry.MaxDelay = 0

		provCalls := 0
		fc := &fixedClassifier{answer: choiceAnswer("billing")}
		errNode, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "prov_err",
			Classifier: fc,
			NodeConfig: workflow.NodeConfig{RetryConfig: retry},
			QuestionsProvider: func(agent.ReadonlyContext) (map[string]classifier.Question, error) {
				provCalls++
				return nil, provBoom
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		sink, _ := newCapturingNode("sink", "")
		_, _, err = runWorkflowViaRunner(t, []workflow.Edge{
			{From: workflow.Start, To: errNode},
			{From: errNode, To: sink},
		}, genai.NewContentFromText("hi", genai.RoleUser))
		if !errors.Is(err, provBoom) || errors.Is(err, workflow.ErrInputValidation) {
			t.Fatalf("provider error = %v, want provBoom without ErrInputValidation", err)
		}
		if provCalls != 2 || len(fc.calls) != 0 {
			t.Errorf("provCalls=%d clfCalls=%d, want 2 and 0", provCalls, len(fc.calls))
		}

		badOutputs := []struct {
			name      string
			out       map[string]classifier.Question
			routeQ    string
			threshold *float64
		}{
			{name: "empty", out: map[string]classifier.Question{}},
			{name: "empty_key", out: map[string]classifier.Question{"": classifier.Binary{}}},
			{name: "typed_nil_q", out: map[string]classifier.Question{"q": (*classifier.Binary)(nil)}},
			{name: "missing_route_q", out: map[string]classifier.Question{"other": classifier.Binary{}}, routeQ: "dept"},
			{name: "score_route_q", out: map[string]classifier.Question{"dept": classifier.Score{Criteria: []any{"a", "b"}}}, routeQ: "dept"},
			{name: "choice_with_threshold", out: map[string]classifier.Question{"dept": triageQuestion}, routeQ: "dept", threshold: new(0.5)},
		}
		for _, tc := range badOutputs {
			t.Run(tc.name, func(t *testing.T) {
				fc := &fixedClassifier{answer: choiceAnswer("billing")}
				n, err := classifier.NewNode(classifier.NodeConfig{
					Name:          "bad_prov",
					Classifier:    fc,
					RouteQuestion: tc.routeQ,
					Threshold:     tc.threshold,
					NodeConfig:    workflow.NodeConfig{RetryConfig: retry},
					QuestionsProvider: func(ctx agent.ReadonlyContext) (map[string]classifier.Question, error) {
						if _, mutable := ctx.(agent.Context); mutable {
							t.Errorf("QuestionsProvider context unexpectedly implemented mutable agent.Context")
						}
						return tc.out, nil
					},
				})
				if err != nil {
					t.Fatal(err)
				}
				_, _, err = runWorkflowViaRunner(t, []workflow.Edge{
					{From: workflow.Start, To: n},
					{From: n, To: sink},
				}, genai.NewContentFromText("hi", genai.RoleUser))
				if !errors.Is(err, workflow.ErrInputValidation) || !errors.Is(err, classifier.ErrInvalidQuestion) {
					t.Fatalf("error = %v, want ErrInputValidation + ErrInvalidQuestion", err)
				}
				if len(fc.calls) != 0 {
					t.Errorf("classifier called %d times, want 0", len(fc.calls))
				}
			})
		}
	})

	t.Run("non_routed_typed_nil_and_undeclared_dynamic_route_and_concurrency", func(t *testing.T) {
		fcNil := &funcClassifier{
			fn: func(context.Context, any, map[string]classifier.Question) (*classifier.Response, error) {
				return &classifier.Response{
					Answers: map[string]classifier.Answer{
						"dept":  choiceAnswer("billing"),
						"other": (*classifier.ChoiceAnswer)(nil),
					},
				}, nil
			},
		}
		nNil, err := classifier.NewNode(classifier.NodeConfig{
			Name:          "nil_ans",
			Classifier:    fcNil,
			Questions:     map[string]classifier.Question{"dept": triageQuestion, "other": triageQuestion},
			RouteQuestion: "dept",
		})
		if err != nil {
			t.Fatal(err)
		}
		sink, _ := newCapturingNode("sink", "")
		if _, _, err := runWorkflowViaRunner(t, []workflow.Edge{
			{From: workflow.Start, To: nNil},
			{From: nNil, To: sink},
		}, genai.NewContentFromText("hi", genai.RoleUser)); !errors.Is(err, classifier.ErrInvalidAnswer) {
			t.Fatalf("typed-nil non-routed answer error = %v, want ErrInvalidAnswer", err)
		}

		fcDyn := &fixedClassifier{answer: classifier.ChoiceAnswer{
			Choice:        "secret-dyn-label",
			Probabilities: map[string]float64{"secret-dyn-label": 0.9, "ok": 0.1},
		}}
		nDyn, err := classifier.NewNode(classifier.NodeConfig{
			Name:          "dyn",
			Classifier:    fcDyn,
			RouteQuestion: "dept",
			Routes:        []workflow.Route{workflow.StringRoute("ok")},
			QuestionsProvider: func(agent.ReadonlyContext) (map[string]classifier.Question, error) {
				return map[string]classifier.Question{
					"dept": classifier.Choice{Criteria: map[string]any{"secret-dyn-label": nil, "ok": nil}},
				}, nil
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		_, _, err = runWorkflowViaRunner(t, []workflow.Edge{
			{From: workflow.Start, To: nDyn},
			{From: nDyn, To: sink, Route: workflow.StringRoute("ok")},
		}, genai.NewContentFromText("hi", genai.RoleUser))
		if !errors.Is(err, classifier.ErrInvalidRoute) || strings.Contains(err.Error(), "secret-dyn-label") {
			t.Fatalf("undeclared dynamic route error = %v, want redacted ErrInvalidRoute", err)
		}

		// Concurrent runs under -race.
		fcConc := &fixedClassifier{answer: choiceAnswer("billing")}
		nConc, err := classifier.NewNode(classifier.NodeConfig{
			Name:          "conc",
			Classifier:    fcConc,
			Questions:     map[string]classifier.Question{"dept": triageQuestion, "urgent": classifier.Binary{}},
			RouteQuestion: "dept",
			AnswerKey:     "ans",
		})
		if err != nil {
			t.Fatal(err)
		}
		var wg sync.WaitGroup
		errs := make(chan error, 8)
		for range 8 {
			wg.Go(func() {
				s1, _ := newCapturingNode("s1", "")
				_, _, runErr := runWorkflowViaRunner(t, []workflow.Edge{
					{From: workflow.Start, To: nConc},
					{From: nConc, To: s1, Route: workflow.Default},
				}, genai.NewContentFromText("hi", genai.RoleUser))
				if runErr != nil {
					errs <- runErr
				}
			})
		}
		wg.Wait()
		close(errs)
		for runErr := range errs {
			t.Errorf("concurrent run failed: %v", runErr)
		}
	})

	t.Run("no_route_multi_question_and_routed_refusal", func(t *testing.T) {
		fc := &funcClassifier{
			fn: func(context.Context, any, map[string]classifier.Question) (*classifier.Response, error) {
				return &classifier.Response{
					Answers: map[string]classifier.Answer{
						"dept":   choiceAnswer("billing"),
						"urgent": classifier.RefusalAnswer{},
					},
				}, nil
			},
		}
		nrNode, err := classifier.NewNode(classifier.NodeConfig{
			Name:       "nr",
			Classifier: fc,
			Questions:  map[string]classifier.Question{"dept": triageQuestion, "urgent": classifier.Binary{}},
			AnswerKey:  "ans",
		})
		if err != nil {
			t.Fatal(err)
		}
		sink, sinkCap := newCapturingNode("sink", "ans")
		wfAgent, err := workflowagent.New(workflowagent.Config{
			Name: "wf",
			Edges: []workflow.Edge{
				{From: workflow.Start, To: nrNode},
				{From: nrNode, To: sink},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		ss := session.InMemoryService()
		cr, _ := ss.Create(t.Context(), &session.CreateRequest{AppName: "test_app", UserID: "user_1"})
		rn, _ := runner.New(runner.Config{AppName: "test_app", Agent: wfAgent, SessionService: ss})
		for ev, runErr := range rn.Run(t.Context(), "user_1", cr.Session.ID(), genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
			if runErr != nil {
				t.Fatalf("no-route run error: %v", runErr)
			}
			if ev != nil && ev.Routes != nil {
				t.Errorf("expected nil ev.Routes for no-route node, got %v", ev.Routes)
			}
		}
		if len(sinkCap.inputs) != 1 {
			t.Errorf("sink inputs = %d, want 1", len(sinkCap.inputs))
		}

		// Routing directly on a refused question fails with ErrInvalidAnswer.
		refNode, err := classifier.NewNode(classifier.NodeConfig{
			Name:          "ref",
			Classifier:    fc,
			Questions:     map[string]classifier.Question{"dept": triageQuestion, "urgent": classifier.Binary{}},
			RouteQuestion: "urgent",
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, _, err := runWorkflowViaRunner(t, []workflow.Edge{
			{From: workflow.Start, To: refNode},
			{From: refNode, To: sink, Route: workflow.Default},
		}, genai.NewContentFromText("hi", genai.RoleUser)); !errors.Is(err, classifier.ErrInvalidAnswer) {
			t.Fatalf("routed refusal error = %v, want ErrInvalidAnswer", err)
		}
	})
}
