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
	"encoding/json"
	"errors"
	"strings"
	"testing"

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

func TestAdversarialRefusalJSONRejection(t *testing.T) {
	t.Parallel()

	var ba classifier.BinaryAnswer
	if err := json.Unmarshal([]byte(`{"type":"refusal","probability":0.5}`), &ba); !errors.Is(err, classifier.ErrInvalidAnswer) {
		t.Errorf("BinaryAnswer.UnmarshalJSON(refusal) = %v, want ErrInvalidAnswer", err)
	}
	var sa classifier.ScoreAnswer
	if err := json.Unmarshal([]byte(`{"type":"refusal","score":0.5,"probabilities":{"0":0.5,"1":0.5}}`), &sa); !errors.Is(err, classifier.ErrInvalidAnswer) {
		t.Errorf("ScoreAnswer.UnmarshalJSON(refusal) = %v, want ErrInvalidAnswer", err)
	}
	var ca classifier.ChoiceAnswer
	if err := json.Unmarshal([]byte(`{"type":"refusal","choice":"a","probabilities":{"a":1.0}}`), &ca); !errors.Is(err, classifier.ErrInvalidAnswer) {
		t.Errorf("ChoiceAnswer.UnmarshalJSON(refusal) = %v, want ErrInvalidAnswer", err)
	}
	for _, raw := range []string{`[]`, `{"type":123}`, `{"type":"refusal","x":null}`, ``} {
		var ra classifier.RefusalAnswer
		if err := ra.UnmarshalJSON([]byte(raw)); !errors.Is(err, classifier.ErrInvalidAnswer) {
			t.Errorf("RefusalAnswer.UnmarshalJSON(%q) = %v, want ErrInvalidAnswer", raw, err)
		}
	}
}

func TestAdversarialQuestionsProviderStateAndMutationIsolation(t *testing.T) {
	t.Parallel()

	origChoiceCriteria := map[string]any{"vip": "VIP", "std": "Standard"}
	origScoreCriteria := []any{"low", "high"}
	var sawTier any

	fc := &funcClassifier{
		fn: func(_ context.Context, _ any, qs map[string]classifier.Question) (*classifier.Response, error) {
			if cq, ok := qs["tier"].(classifier.Choice); ok {
				cq.Criteria["injected"] = "evil"
				delete(cq.Criteria, "vip")
			}
			if sq, ok := qs["risk"].(classifier.Score); ok {
				sq.Criteria[0] = "tampered"
			}
			return &classifier.Response{
				Answers: map[string]classifier.Answer{
					"tier": classifier.ChoiceAnswer{Choice: "vip", Probabilities: map[string]float64{"vip": 0.9, "std": 0.1}},
					"risk": classifier.ScoreAnswer{Score: 0.5, Probabilities: map[int]float64{0: 0.5, 1: 0.5}, Confidence: new(0.0)},
				},
			}, nil
		},
	}

	node, err := classifier.NewNode(classifier.NodeConfig{
		Name:          "dyn",
		Classifier:    fc,
		RouteQuestion: "tier",
		AnswerKey:     "ans",
		QuestionsProvider: func(ctx agent.ReadonlyContext) (map[string]classifier.Question, error) {
			v, getErr := ctx.ReadonlyState().Get("tier_hint")
			if getErr != nil {
				return nil, getErr
			}
			sawTier = v
			return map[string]classifier.Question{
				"tier": classifier.Choice{Instructions: "pick", Criteria: origChoiceCriteria},
				"risk": classifier.Score{Instructions: "rate", Criteria: origScoreCriteria},
			}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	vipNode, vipSink := newCapturingNode("vip", "ans")
	defNode, _ := newCapturingNode("def", "")
	wfAgent, err := workflowagent.New(workflowagent.Config{
		Name: "wf",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: node},
			{From: node, To: vipNode, Route: workflow.StringRoute("vip")},
			{From: node, To: defNode, Route: workflow.Default},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	ss := session.InMemoryService()
	cr, err := ss.Create(t.Context(), &session.CreateRequest{
		AppName: "test_app",
		UserID:  "user_1",
		State:   map[string]any{"tier_hint": "enterprise"},
	})
	if err != nil {
		t.Fatal(err)
	}
	rn, err := runner.New(runner.Config{AppName: "test_app", Agent: wfAgent, SessionService: ss})
	if err != nil {
		t.Fatal(err)
	}
	for _, runErr := range rn.Run(t.Context(), "user_1", cr.Session.ID(), genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
		if runErr != nil {
			t.Fatalf("runner.Run() error: %v", runErr)
		}
	}
	if sawTier != "enterprise" {
		t.Errorf("ReadonlyState tier_hint = %v, want enterprise", sawTier)
	}
	if diff := cmp.Diff(map[string]any{"vip": "VIP", "std": "Standard"}, origChoiceCriteria); diff != "" {
		t.Errorf("origChoiceCriteria mutated (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]any{"low", "high"}, origScoreCriteria); diff != "" {
		t.Errorf("origScoreCriteria mutated (-want +got):\n%s", diff)
	}
	if len(vipSink.states) != 1 {
		t.Fatalf("vip sink count = %d, want 1", len(vipSink.states))
	}
	riskState := vipSink.states[0].(map[string]any)["risk"].(map[string]any)
	if conf, ok := riskState["confidence"].(float64); !ok || conf != 0.0 {
		t.Errorf("bimodal ScoreAnswer confidence = %#v, want float64(0.0)", riskState["confidence"])
	}
}

func TestAdversarialDynamicBinaryThresholdAndMixedUnknownRoutes(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name     string
		prob     float64
		wantTrue bool
	}{
		{name: "above", prob: 0.71, wantTrue: true},
		{name: "equal", prob: 0.70, wantTrue: true},
		{name: "below", prob: 0.69, wantTrue: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			node, err := classifier.NewNode(classifier.NodeConfig{
				Name:          "dyn_bin",
				Classifier:    &fixedClassifier{answer: classifier.BinaryAnswer{Probability: tc.prob}},
				RouteQuestion: "flag",
				Threshold:     new(0.70),
				QuestionsProvider: func(agent.ReadonlyContext) (map[string]classifier.Question, error) {
					return map[string]classifier.Question{"flag": classifier.Binary{Instructions: "flag?"}}, nil
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			tNode, tSink := newCapturingNode("yes", "")
			fNode, fSink := newCapturingNode("no", "")
			defNode, _ := newCapturingNode("def", "")
			if _, _, err := runWorkflowViaRunner(t, []workflow.Edge{
				{From: workflow.Start, To: node},
				{From: node, To: tNode, Route: workflow.BoolRoute(true)},
				{From: node, To: fNode, Route: workflow.BoolRoute(false)},
				{From: node, To: defNode, Route: workflow.Default},
			}, genai.NewContentFromText("hi", genai.RoleUser)); err != nil {
				t.Fatalf("runWorkflowViaRunner() error: %v", err)
			}
			if (len(tSink.inputs) == 1) != tc.wantTrue || (len(fSink.inputs) == 1) == tc.wantTrue {
				t.Errorf("prob=%v got true=%d false=%d, wantTrue=%v", tc.prob, len(tSink.inputs), len(fSink.inputs), tc.wantTrue)
			}
		})
	}

	// Mixed-kind unknown outgoing edges are reported in deterministic (Kind, Label) order.
	node, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "mixed",
		Classifier: &fixedClassifier{answer: choiceAnswer("billing")},
		Questions:  map[string]classifier.Question{"dept": triageQuestion},
		Routes:     []workflow.Route{workflow.StringRoute("ok")},
		RouteFunc: func(agent.ReadonlyContext, *classifier.Response) ([]workflow.Route, error) {
			return []workflow.Route{workflow.StringRoute("ok")}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	okNode, _ := newCapturingNode("ok", "")
	u1, _ := newCapturingNode("u1", "")
	u2, _ := newCapturingNode("u2", "")
	u3, _ := newCapturingNode("u3", "")
	u4, _ := newCapturingNode("u4", "")
	u5, _ := newCapturingNode("u5", "")
	_, err = workflow.New("wf", []workflow.Edge{
		{From: workflow.Start, To: node},
		{From: node, To: okNode, Route: workflow.StringRoute("ok")},
		{From: node, To: u1, Route: workflow.MultiRoute[string]{}},
		{From: node, To: u2, Route: workflow.IntRoute(1)},
		{From: node, To: u3, Route: workflow.BoolRoute(true)},
		{From: node, To: u4, Route: workflow.StringRoute("1")},
		{From: node, To: u5, Route: workflow.StringRoute("0")},
	})
	if !errors.Is(err, classifier.ErrInvalidRoute) {
		t.Fatalf("mixed unknown error = %v, want ErrInvalidRoute", err)
	}
	if want := `["0", "1", true, 1, []]`; !strings.Contains(err.Error(), want) {
		t.Errorf("error %q does not contain deterministic order %s", err.Error(), want)
	}
}

func TestAdversarialScoreConfidenceIntRoutesDedupAndThoughtSchema(t *testing.T) {
	t.Parallel()

	// Non-nil positive ScoreAnswer confidence, IntRoute, and MultiRoute[IntRoute] end-to-end routing.
	fc := &funcClassifier{
		fn: func(context.Context, any, map[string]classifier.Question) (*classifier.Response, error) {
			return &classifier.Response{
				Answers: map[string]classifier.Answer{
					"s": classifier.ScoreAnswer{Score: 1.5, Probabilities: map[int]float64{0: 0.1, 1: 0.3, 2: 0.6}, Confidence: new(0.85)},
				},
			}, nil
		},
	}
	var selected workflow.IntRoute
	intNode, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "int_rf",
		Classifier: fc,
		Questions:  map[string]classifier.Question{"s": classifier.Score{Criteria: []any{"0", "1", "2"}}},
		Routes:     []workflow.Route{workflow.IntRoute(1), workflow.IntRoute(2), workflow.IntRoute(3)},
		AnswerKey:  "scores",
		RouteFunc: func(agent.ReadonlyContext, *classifier.Response) ([]workflow.Route, error) {
			return []workflow.Route{selected}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		route   workflow.IntRoute
		wantOne int
		wantHi  int
	}{
		{route: 1, wantOne: 1, wantHi: 0},
		{route: 3, wantOne: 0, wantHi: 1},
	} {
		selected = tc.route
		oneNode, oneSink := newCapturingNode("one", "scores")
		hiNode, hiSink := newCapturingNode("hi", "scores")
		if _, _, err := runWorkflowViaRunner(t, []workflow.Edge{
			{From: workflow.Start, To: intNode},
			{From: intNode, To: oneNode, Route: workflow.IntRoute(1)},
			{From: intNode, To: hiNode, Route: workflow.MultiRoute[workflow.IntRoute]{workflow.IntRoute(2), workflow.IntRoute(3)}},
		}, genai.NewContentFromText("hi", genai.RoleUser)); err != nil {
			t.Fatalf("route=%d IntRoute/MultiRoute run error: %v", tc.route, err)
		}
		if len(oneSink.inputs) != tc.wantOne || len(hiSink.inputs) != tc.wantHi {
			t.Fatalf("route=%d one=%d hi=%d, want %d and %d", tc.route, len(oneSink.inputs), len(hiSink.inputs), tc.wantOne, tc.wantHi)
		}
		sink := oneSink
		if tc.wantHi == 1 {
			sink = hiSink
		}
		if got := sink.states[0].(map[string]any)["s"].(map[string]any)["confidence"]; got != 0.85 {
			t.Errorf("route=%d score confidence = %#v, want 0.85", tc.route, got)
		}
	}

	// RouteFunc returning nil fires Default.
	nilRFNode, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "nil_rf",
		Classifier: fc,
		Questions:  map[string]classifier.Question{"s": classifier.Score{Criteria: []any{"0", "1", "2"}}},
		RouteFunc: func(agent.ReadonlyContext, *classifier.Response) ([]workflow.Route, error) {
			return nil, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defNode, defSink := newCapturingNode("def", "")
	if _, _, err := runWorkflowViaRunner(t, []workflow.Edge{
		{From: workflow.Start, To: nilRFNode},
		{From: nilRFNode, To: defNode, Route: workflow.Default},
	}, genai.NewContentFromText("hi", genai.RoleUser)); err != nil {
		t.Fatalf("nil RouteFunc error: %v", err)
	}
	if len(defSink.inputs) != 1 {
		t.Errorf("Default sink count = %d, want 1", len(defSink.inputs))
	}

	// RouteFunc duplicate wire strings preserve first-seen order and deleting/adding/poisoning resp.Answers leaves snapshot intact.
	dedupFC := &funcClassifier{
		fn: func(context.Context, any, map[string]classifier.Question) (*classifier.Response, error) {
			return &classifier.Response{
				Answers: map[string]classifier.Answer{
					"dept": choiceAnswer("billing"),
					"flag": classifier.BinaryAnswer{Probability: 0.9, Confidence: new(0.8)},
				},
			}, nil
		},
	}
	dedupNode, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "dedup_rf",
		Classifier: dedupFC,
		Questions:  map[string]classifier.Question{"dept": triageQuestion, "flag": classifier.Binary{}},
		AnswerKey:  "snap",
		RouteFunc: func(_ agent.ReadonlyContext, resp *classifier.Response) ([]workflow.Route, error) {
			delete(resp.Answers, "dept")
			resp.Answers["flag"] = (*classifier.BinaryAnswer)(nil)
			resp.Answers["poison"] = classifier.RefusalAnswer{}
			return []workflow.Route{
				workflow.StringRoute("b"),
				workflow.IntRoute(1),
				workflow.StringRoute("b"),
				workflow.StringRoute("1"),
			}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	bNode, bSink := newCapturingNode("b", "snap")
	wfAgent, err := workflowagent.New(workflowagent.Config{
		Name: "wf",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: dedupNode},
			{From: dedupNode, To: bNode, Route: workflow.Default},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	ss := session.InMemoryService()
	cr, _ := ss.Create(t.Context(), &session.CreateRequest{AppName: "test_app", UserID: "user_1"})
	rn, _ := runner.New(runner.Config{AppName: "test_app", Agent: wfAgent, SessionService: ss})
	var sawRoutes []string
	for ev, runErr := range rn.Run(t.Context(), "user_1", cr.Session.ID(), genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
		if runErr != nil {
			t.Fatalf("dedup run error: %v", runErr)
		}
		if ev != nil && len(ev.Routes) > 0 {
			sawRoutes = ev.Routes
		}
	}
	if diff := cmp.Diff([]string{"b", "1"}, sawRoutes); diff != "" {
		t.Errorf("ev.Routes mismatch (-want +got):\n%s", diff)
	}
	snap := bSink.states[0].(map[string]any)
	if _, hasDept := snap["dept"]; !hasDept {
		t.Errorf("snapshot lost dept after RouteFunc deleted it")
	}
	if _, hasPoison := snap["poison"]; hasPoison {
		t.Errorf("snapshot gained poison entry added by RouteFunc")
	}
	if got := snap["flag"].(map[string]any)["probability"]; got != 0.9 {
		t.Errorf("snapshot flag.probability = %v, want 0.9", got)
	}

	// Node with InputSchema rejects genai.Content whose Thought: true part also carries FunctionCall.
	schemaNode, err := classifier.NewNode(classifier.NodeConfig{
		Name:        "schema",
		Classifier:  &fixedClassifier{answer: choiceAnswer("billing")},
		Question:    triageQuestion,
		InputSchema: &jsonschema.Schema{Type: "string"},
	})
	if err != nil {
		t.Fatal(err)
	}
	thoughtWithCall := &genai.Content{
		Parts: []*genai.Part{
			{Thought: true, Text: "hmm", FunctionCall: &genai.FunctionCall{Name: "tool"}},
			{Text: "hello"},
		},
	}
	if _, err := schemaNode.ValidateInput(thoughtWithCall); !errors.Is(err, classifier.ErrInvalidInput) {
		t.Errorf("ValidateInput(Thought+FunctionCall) = %v, want ErrInvalidInput", err)
	}
}
