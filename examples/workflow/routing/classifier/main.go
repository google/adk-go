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

// Package main routes support tickets in a workflow graph by evaluating a
// department Choice question and an urgency Score rubric in one Gemini
// Decisions API call.
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/exp/classifier/geminidecisions"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

const (
	triageStateKey           = "triage"
	escalationScoreThreshold = 1.5

	routeBilling   = "billing"
	routeTechnical = "technical"
	routeGeneral   = "general"
	routeEscalate  = "escalate"
	routeRefused   = "refused"
)

func main() {
	ctx := context.Background()
	log.SetFlags(0)

	clf, err := geminidecisions.New(geminidecisions.Config{})
	if err != nil {
		log.Fatalf("geminidecisions.New: %v", err)
	}

	root, err := newTriageAgent(clf)
	if err != nil {
		log.Fatalf("newTriageAgent: %v", err)
	}

	l := full.NewLauncher()
	if err := l.Execute(ctx, &launcher.Config{
		AgentLoader: agent.NewSingleLoader(root),
	}, os.Args[1:]); err != nil {
		log.Fatalf("Run failed: %v\n\n%s", err, l.CommandLineSyntax())
	}
}

func newTriageAgent(clf classifier.Classifier) (agent.Agent, error) {
	// Evaluate department and urgency in one multi-question classifier.Node call
	// rather than chaining single-question nodes as in adk-python's
	// classifier_node sample.
	triageNode, err := classifier.NewNode(classifier.NodeConfig{
		Name:       "triage",
		Classifier: clf,
		AnswerKey:  triageStateKey,
		Questions: map[string]classifier.Question{
			"department": classifier.Choice{
				Instructions: "Which support team should handle this customer ticket?",
				Criteria: map[string]any{
					routeBilling:   "Invoices, refunds, duplicate charges, or subscription changes.",
					routeTechnical: "Bugs, errors, crashes, outages, or API failures.",
					routeGeneral:   "Account questions, feature requests, or general feedback.",
				},
			},
			"urgency": classifier.Score{
				Instructions: "How urgent is this ticket for the customer?",
				Criteria: []any{
					"Routine inquiry or feedback with no blocked work.",
					"Degraded feature or billing discrepancy needing same-day follow-up.",
					"Active production outage or total loss of access needing immediate escalation.",
				},
			},
		},
		RouteFunc: selectSupportRoute,
		Routes: []workflow.Route{
			workflow.StringRoute(routeBilling),
			workflow.StringRoute(routeTechnical),
			workflow.StringRoute(routeGeneral),
			workflow.StringRoute(routeEscalate),
			workflow.StringRoute(routeRefused),
		},
	})
	if err != nil {
		return nil, fmt.Errorf("classifier.NewNode: %w", err)
	}

	billing := workflow.NewFunctionNode("handle_billing", queueHandler(routeBilling), workflow.NodeConfig{})
	technical := workflow.NewFunctionNode("handle_technical", queueHandler(routeTechnical), workflow.NodeConfig{})
	general := workflow.NewFunctionNode("handle_general", queueHandler(routeGeneral), workflow.NodeConfig{})
	escalate := workflow.NewFunctionNode("handle_escalation", queueHandler(routeEscalate), workflow.NodeConfig{})
	refused := workflow.NewFunctionNode("handle_refusal", handleRefusal, workflow.NodeConfig{})

	return workflowagent.New(workflowagent.Config{
		Name:        "support_triage",
		Description: "Triages support tickets by department and urgency in one Gemini Decisions API call.",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: triageNode},
			{From: triageNode, To: billing, Route: workflow.StringRoute(routeBilling)},
			{From: triageNode, To: technical, Route: workflow.StringRoute(routeTechnical)},
			{From: triageNode, To: general, Route: workflow.StringRoute(routeGeneral)},
			{From: triageNode, To: escalate, Route: workflow.StringRoute(routeEscalate)},
			{From: triageNode, To: refused, Route: workflow.StringRoute(routeRefused)},
		},
	})
}

func selectSupportRoute(_ agent.ReadonlyContext, resp *classifier.Response) ([]workflow.Route, error) {
	if _, refused := resp.Answers["department"].(classifier.RefusalAnswer); refused {
		return []workflow.Route{workflow.StringRoute(routeRefused)}, nil
	}
	if _, refused := resp.Answers["urgency"].(classifier.RefusalAnswer); refused {
		return []workflow.Route{workflow.StringRoute(routeRefused)}, nil
	}

	dept, ok := resp.Answers["department"].(classifier.ChoiceAnswer)
	if !ok {
		return nil, errors.New("missing choice answer for department")
	}
	urgency, ok := resp.Answers["urgency"].(classifier.ScoreAnswer)
	if !ok {
		return nil, errors.New("missing score answer for urgency")
	}

	if urgency.Score >= escalationScoreThreshold {
		return []workflow.Route{workflow.StringRoute(routeEscalate)}, nil
	}
	return []workflow.Route{workflow.StringRoute(dept.Choice)}, nil
}

func queueHandler(queue string) func(agent.Context, string) (string, error) {
	return func(ctx agent.Context, ticket string) (string, error) {
		dept, urgency := readTriageSummary(ctx.ReadonlyState())
		return fmt.Sprintf("[%s | dept=%s urgency=%.2f] %s", queue, dept, urgency, ticket), nil
	}
}

// handleRefusal omits the input text because it was blocked by content policy.
func handleRefusal(_ agent.Context, _ string) (string, error) {
	return "[refused] ticket could not be evaluated due to content policy.", nil
}

func readTriageSummary(st session.ReadonlyState) (string, float64) {
	raw, err := st.Get(triageStateKey)
	if err != nil {
		return "unknown", 0
	}
	answers, ok := raw.(map[string]any)
	if !ok {
		return "unknown", 0
	}
	dept := "unknown"
	if deptMap, ok := answers["department"].(map[string]any); ok {
		if choice, ok := deptMap["choice"].(string); ok {
			dept = choice
		}
	}
	var urgency float64
	if urgMap, ok := answers["urgency"].(map[string]any); ok {
		urgency, _ = urgMap["score"].(float64)
	}
	return dept, urgency
}
