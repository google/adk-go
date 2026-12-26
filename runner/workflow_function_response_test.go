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

package runner_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/workflow"
)

// TestRun_FunctionResponseResumesWorkflowSubAgent checks that when a sequential
// or parallel agent is the root, a user function response is routed to the
// sub-agent that made the long-running call, on that sub-agent's branch, instead
// of re-running the root.
func TestRun_FunctionResponseResumesWorkflowSubAgent(t *testing.T) {
	tests := []struct {
		name       string
		newRoot    func(caller, other agent.Agent) (agent.Agent, error)
		wantBranch string
		// wantOtherCalls is how many times the other agent calls its model
		// in total. It runs at most once, on the first turn.
		wantOtherCalls int
	}{
		{
			name: "parallel",
			newRoot: func(caller, other agent.Agent) (agent.Agent, error) {
				return parallelagent.New(parallelagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{caller, other}}})
			},
			wantBranch:     "root.caller",
			wantOtherCalls: 1,
		},
		{
			name: "sequential, caller runs second",
			newRoot: func(caller, other agent.Agent) (agent.Agent, error) {
				return sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{other, caller}}})
			},
			wantBranch:     "",
			wantOtherCalls: 1,
		},
		{
			name: "sequential, caller runs first",
			newRoot: func(caller, other agent.Agent) (agent.Agent, error) {
				return sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{caller, other}}})
			},
			wantBranch:     "",
			wantOtherCalls: 1,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			approve, err := functiontool.New(functiontool.Config{Name: "approve", Description: "approve", IsLongRunning: true},
				func(agent.Context, struct{}) (map[string]any, error) { return nil, nil })
			if err != nil {
				t.Fatal(err)
			}
			callerModel := &testutil.MockModel{Responses: []*genai.Content{
				{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "approve", Args: map[string]any{}}}}},
				genai.NewContentFromText("approved", genai.RoleModel),
			}}
			otherModel := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromText("other answer", genai.RoleModel),
			}}
			caller, err := llmagent.New(llmagent.Config{Name: "caller", Model: callerModel, Tools: []tool.Tool{approve}})
			if err != nil {
				t.Fatal(err)
			}
			other, err := llmagent.New(llmagent.Config{Name: "other", Model: otherModel})
			if err != nil {
				t.Fatal(err)
			}
			root, err := tc.newRoot(caller, other)
			if err != nil {
				t.Fatal(err)
			}
			sessionService := session.InMemoryService()
			r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: sessionService})
			if err != nil {
				t.Fatal(err)
			}
			created, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u"})
			if err != nil {
				t.Fatal(err)
			}
			sessionID := created.Session.ID()

			for _, err := range r.Run(ctx, "u", sessionID, genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("first Run() error = %v", err)
				}
			}

			response := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "approve", Response: map[string]any{"ok": true}}}}}
			var got []*session.Event
			for ev, err := range r.Run(ctx, "u", sessionID, response, agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("resume Run() error = %v", err)
				}
				got = append(got, ev)
			}

			if len(got) != 1 {
				t.Fatalf("resume yielded %d events, want 1 from the caller", len(got))
			}
			if got[0].Author != "caller" || got[0].Branch != tc.wantBranch {
				t.Errorf("resume event author=%q branch=%q, want author=%q branch=%q", got[0].Author, got[0].Branch, "caller", tc.wantBranch)
			}
			if text := got[0].Content.Parts[0].Text; text != "approved" {
				t.Errorf("resume event text = %q, want %q", text, "approved")
			}
			if n := len(callerModel.Requests); n != 2 {
				t.Fatalf("caller called the model %d times, want 2", n)
			}
			if !hasFunctionResponse(callerModel.Requests[1].Contents, "call-1") {
				t.Errorf("caller's second model request has no function response for call-1")
			}
			if n := len(otherModel.Requests); n != tc.wantOtherCalls {
				t.Errorf("other agent called the model %d times, want %d (it must not re-run on resume)", n, tc.wantOtherCalls)
			}
		})
	}
}

func hasFunctionResponse(contents []*genai.Content, callID string) bool {
	for _, c := range contents {
		for _, p := range c.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.ID == callID {
				return true
			}
		}
	}
	return false
}

// TestRun_FunctionResponseInsideGraphWorkflowResumesWorkflow checks that an
// adk_request_input response to a node of a graph workflow goes through the
// workflow, at the root or nested, so Workflow.Resume runs the downstream nodes.
// Running the node agent on its own would ask for input again.
func TestRun_FunctionResponseInsideGraphWorkflowResumesWorkflow(t *testing.T) {
	tests := []struct {
		name    string
		newRoot func(wf agent.Agent) (agent.Agent, error)
	}{
		{
			name:    "graph workflow root",
			newRoot: func(wf agent.Agent) (agent.Agent, error) { return wf, nil },
		},
		{
			name: "graph workflow under sequential",
			newRoot: func(wf agent.Agent) (agent.Agent, error) {
				return sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{wf}}})
			},
		},
		{
			name: "graph workflow under parallel",
			newRoot: func(wf agent.Agent) (agent.Agent, error) {
				return parallelagent.New(parallelagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{wf}}})
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			b, d := joinResumeAgent(t, "b", "B", true), joinResumeAgent(t, "d", "D", false)
			bn, dn := joinResumeAgentNode(t, b), joinResumeAgentNode(t, d)
			wf, err := workflowagent.New(workflowagent.Config{
				Name: "wf", SubAgents: []agent.Agent{b, d},
				Edges: []workflow.Edge{{From: workflow.Start, To: bn}, {From: bn, To: dn}},
			})
			if err != nil {
				t.Fatal(err)
			}
			root, err := tc.newRoot(wf)
			if err != nil {
				t.Fatal(err)
			}
			r, err := runner.New(runner.Config{AppName: "repro", Agent: root, SessionService: session.InMemoryService(), AutoCreateSession: true})
			if err != nil {
				t.Fatal(err)
			}
			for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatal(err)
				}
			}
			sawD := false
			for ev, err := range r.Run(t.Context(), "u", "s", resumeContent("b", workflow.WorkflowInputFunctionCallName, "approved"), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("resume error: %v", err)
				}
				if ev.Author == "d" && ev.Content != nil {
					sawD = true
				}
			}
			if !sawD {
				t.Error("resume did not reach downstream node d")
			}
		})
	}
}

// TestRun_FunctionResponseRerunsNodeWithTriggeringInput checks that a re-entry
// node with two incoming edges reruns on resume with the input it paused with.
// The first declared edge comes from a node that finished but routed elsewhere,
// and its output must not replace the input from the node that triggered the
// pause. With the wrong input the node asks again under another interrupt ID
// and the answer never reaches it.
func TestRun_FunctionResponseRerunsNodeWithTriggeringInput(t *testing.T) {
	a := workflow.NewEmittingFunctionNode("a", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Routes = []string{"skip"}
		ev.Output = "A"
		return nil, emit(ev)
	}, workflow.NodeConfig{})
	b := workflow.NewFunctionNode("b", func(agent.Context, string) (string, error) { return "B", nil }, workflow.NodeConfig{})

	var inputs []string
	var answer any
	ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, in string, emit func(*session.Event) error) (any, error) {
		inputs = append(inputs, in)
		reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "ask-" + in})
		if err != nil {
			return nil, err
		}
		answer = reply
		return reply, nil
	}, workflow.NodeConfig{RerunOnResume: new(true)})

	wf, err := workflowagent.New(workflowagent.Config{
		Name: "wf",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: a},
			{From: a, To: ask, Route: workflow.StringRoute("go")},
			{From: a, To: b, Route: workflow.StringRoute("skip")},
			{From: b, To: ask},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runResumeTurn(t, wf, resumeContent("ask-B", workflow.WorkflowInputFunctionCallName, "yes"), nil); err != nil {
		t.Fatalf("resume error: %v", err)
	}
	if want := []string{"B", "B"}; !slices.Equal(inputs, want) || answer != "yes" {
		t.Errorf("ask ran with inputs %q and got the answer %v, want inputs %q and the answer yes", inputs, answer, want)
	}
}

// TestRun_FunctionResponseRerunsNodeAfterLoop checks the same for a node
// reached at the end of a validate and fix loop. The validator routes "retry"
// on its first visit and nothing on its second, so the second visit takes the
// Default edge into the re-entry node. The route of the first visit must not
// count against that edge on resume.
func TestRun_FunctionResponseRerunsNodeAfterLoop(t *testing.T) {
	visits := 0
	validate := workflow.NewEmittingFunctionNode("validate", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		visits++
		if visits > 1 {
			return "valid", nil
		}
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Routes = []string{"retry"}
		ev.Output = "invalid"
		return nil, emit(ev)
	}, workflow.NodeConfig{})
	fix := workflow.NewFunctionNode("fix", func(agent.Context, string) (string, error) { return "fixed", nil }, workflow.NodeConfig{})

	var inputs []string
	var answer any
	ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, in string, emit func(*session.Event) error) (any, error) {
		inputs = append(inputs, in)
		reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "ask-" + in})
		if err != nil {
			return nil, err
		}
		answer = reply
		return reply, nil
	}, workflow.NodeConfig{RerunOnResume: new(true)})

	wf, err := workflowagent.New(workflowagent.Config{
		Name: "wf",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: validate},
			{From: validate, To: fix, Route: workflow.StringRoute("retry")},
			{From: fix, To: validate, Route: workflow.Default},
			{From: fix, To: ask, Route: workflow.StringRoute("give up")},
			{From: validate, To: ask, Route: workflow.Default},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runResumeTurn(t, wf, resumeContent("ask-valid", workflow.WorkflowInputFunctionCallName, "yes"), nil); err != nil {
		t.Fatalf("resume error: %v", err)
	}
	if want := []string{"valid", "valid"}; !slices.Equal(inputs, want) || answer != "yes" {
		t.Errorf("ask ran with inputs %q and got the answer %v, want inputs %q and the answer yes", inputs, answer, want)
	}
}

// TestRun_FunctionResponseRerunsNodeAfterRetry checks a predecessor that is
// retried. Its first attempt routes "skip" and fails, and the retry succeeds
// without a route and takes the Default edge into the re-entry node. The route
// of the failed attempt must not count against that edge on resume.
func TestRun_FunctionResponseRerunsNodeAfterRetry(t *testing.T) {
	attempts := 0
	check := workflow.NewEmittingFunctionNode("check", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		attempts++
		if attempts == 1 {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Routes = []string{"skip"}
			if err := emit(ev); err != nil {
				return nil, err
			}
			return nil, errors.New("scripted failure")
		}
		return "checked", nil
	}, workflow.NodeConfig{RetryConfig: &workflow.RetryConfig{MaxAttempts: 2}})
	skip := workflow.NewFunctionNode("skip", func(agent.Context, any) (string, error) { return "skipped", nil }, workflow.NodeConfig{})
	// other has output and comes first among the edges into ask, but its
	// edge never fires.
	other := workflow.NewFunctionNode("other", func(agent.Context, any) (string, error) { return "other", nil }, workflow.NodeConfig{})

	var inputs []string
	var answer any
	ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, in string, emit func(*session.Event) error) (any, error) {
		inputs = append(inputs, in)
		reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "ask-" + in})
		if err != nil {
			return nil, err
		}
		answer = reply
		return reply, nil
	}, workflow.NodeConfig{RerunOnResume: new(true)})

	wf, err := workflowagent.New(workflowagent.Config{
		Name: "wf",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: other},
			{From: workflow.Start, To: check},
			{From: other, To: ask, Route: workflow.StringRoute("never")},
			{From: check, To: skip, Route: workflow.StringRoute("skip")},
			{From: skip, To: ask},
			{From: check, To: ask, Route: workflow.Default},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runResumeTurn(t, wf, resumeContent("ask-checked", workflow.WorkflowInputFunctionCallName, "yes"), nil); err != nil {
		t.Fatalf("resume error: %v", err)
	}
	if want := []string{"checked", "checked"}; attempts != 2 || !slices.Equal(inputs, want) || answer != "yes" {
		t.Errorf("check ran %d times, ask ran with inputs %q and got the answer %v, want 2 runs, inputs %q and the answer yes", attempts, inputs, answer, want)
	}
}

// TestRun_FunctionResponseRerunsNodeTriggeredOverStart checks a re-entry node
// that was triggered over its START edge while another predecessor with output
// routed elsewhere. It must rerun with the workflow input, as adk-python does,
// not with that predecessor's output.
func TestRun_FunctionResponseRerunsNodeTriggeredOverStart(t *testing.T) {
	a := workflow.NewEmittingFunctionNode("a", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Routes = []string{"skip"}
		ev.Output = "A"
		return nil, emit(ev)
	}, workflow.NodeConfig{})
	b := workflow.NewFunctionNode("b", func(agent.Context, any) (any, error) { return nil, nil }, workflow.NodeConfig{})

	var inputs []string
	var answer any
	ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, in string, emit func(*session.Event) error) (any, error) {
		inputs = append(inputs, in)
		reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "ask-" + in})
		if err != nil {
			return nil, err
		}
		answer = reply
		return reply, nil
	}, workflow.NodeConfig{RerunOnResume: new(true)})

	wf, err := workflowagent.New(workflowagent.Config{
		Name: "wf",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: a},
			{From: a, To: ask, Route: workflow.StringRoute("go")},
			{From: a, To: b, Route: workflow.StringRoute("skip")},
			{From: workflow.Start, To: ask},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runResumeTurn(t, wf, resumeContent("ask-start", workflow.WorkflowInputFunctionCallName, "yes"), nil); err != nil {
		t.Fatalf("resume error: %v", err)
	}
	if want := []string{"start", "start"}; !slices.Equal(inputs, want) || answer != "yes" {
		t.Errorf("ask ran with inputs %q and got the answer %v, want inputs %q and the answer yes", inputs, answer, want)
	}
}

// TestRun_FunctionResponseRerunsNodeBesidePausedPredecessor checks that a
// predecessor waiting on its own interrupt is not taken for the trigger. It
// emitted output before it paused, but a waiting node schedules no successors.
func TestRun_FunctionResponseRerunsNodeBesidePausedPredecessor(t *testing.T) {
	done := workflow.NewFunctionNode("done", func(agent.Context, string) (string, error) { return "done", nil }, workflow.NodeConfig{})
	waiting := workflow.NewEmittingFunctionNode("waiting", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = "not yet"
		if err := emit(ev); err != nil {
			return nil, err
		}
		_, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "waiting"})
		return nil, err
	}, workflow.NodeConfig{})

	var inputs []string
	var answer any
	ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, in string, emit func(*session.Event) error) (any, error) {
		inputs = append(inputs, in)
		reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "ask-" + in})
		if err != nil {
			return nil, err
		}
		answer = reply
		return reply, nil
	}, workflow.NodeConfig{RerunOnResume: new(true)})

	wf, err := workflowagent.New(workflowagent.Config{
		Name: "wf",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: done},
			{From: workflow.Start, To: waiting},
			{From: waiting, To: ask, Route: workflow.Default},
			{From: done, To: ask},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runResumeTurn(t, wf, resumeContent("ask-done", workflow.WorkflowInputFunctionCallName, "yes"), nil); err != nil {
		t.Fatalf("resume error: %v", err)
	}
	if want := []string{"done", "done"}; !slices.Equal(inputs, want) || answer != "yes" {
		t.Errorf("ask ran with inputs %q and got the answer %v, want inputs %q and the answer yes", inputs, answer, want)
	}
}

// TestRun_FunctionResponseSkipsSiblingsOfGraphWorkflow checks that a composite
// root does not re-run the sub-agents ahead of or beside a graph workflow when
// a node of the workflow gets its adk_request_input response. The LLM sibling
// would fail on a response it never saw the call for. Sub-agents after the
// workflow in a sequence still run.
func TestRun_FunctionResponseSkipsSiblingsOfGraphWorkflow(t *testing.T) {
	tests := []struct {
		name      string
		newRoot   func(subAgents ...agent.Agent) (agent.Agent, error)
		withAfter bool
	}{
		{
			name: "sequential, sibling ahead",
			newRoot: func(subAgents ...agent.Agent) (agent.Agent, error) {
				return sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: subAgents}})
			},
		},
		{
			name: "sequential, sub-agent after the workflow runs",
			newRoot: func(subAgents ...agent.Agent) (agent.Agent, error) {
				return sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: subAgents}})
			},
			withAfter: true,
		},
		{
			name: "sequential inside sequential",
			newRoot: func(subAgents ...agent.Agent) (agent.Agent, error) {
				inner, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "inner", SubAgents: subAgents}})
				if err != nil {
					return nil, err
				}
				return sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{inner}}})
			},
		},
		{
			name: "parallel",
			newRoot: func(subAgents ...agent.Agent) (agent.Agent, error) {
				return parallelagent.New(parallelagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: subAgents}})
			},
		},
		{
			name: "parallel, sibling after the workflow",
			newRoot: func(subAgents ...agent.Agent) (agent.Agent, error) {
				return parallelagent.New(parallelagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{subAgents[1], subAgents[0]}}})
			},
		},
		{
			name: "loop",
			newRoot: func(subAgents ...agent.Agent) (agent.Agent, error) {
				return loopagent.New(loopagent.Config{AgentConfig: agent.Config{Name: "root", SubAgents: subAgents}, MaxIterations: 1})
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			otherModel := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("other answer", genai.RoleModel)}}
			other, err := llmagent.New(llmagent.Config{Name: "other", Model: otherModel})
			if err != nil {
				t.Fatal(err)
			}
			b, d := joinResumeAgent(t, "b", "B", true), joinResumeAgent(t, "d", "D", false)
			bn, dn := joinResumeAgentNode(t, b), joinResumeAgentNode(t, d)
			wf, err := workflowagent.New(workflowagent.Config{
				Name: "wf", SubAgents: []agent.Agent{b, d},
				Edges: []workflow.Edge{{From: workflow.Start, To: bn}, {From: bn, To: dn}},
			})
			if err != nil {
				t.Fatal(err)
			}
			subAgents := []agent.Agent{other, wf}
			if tc.withAfter {
				subAgents = append(subAgents, joinResumeAgent(t, "after", "A", false))
			}
			root, err := tc.newRoot(subAgents...)
			if err != nil {
				t.Fatal(err)
			}
			r, err := runner.New(runner.Config{AppName: "repro", Agent: root, SessionService: session.InMemoryService(), AutoCreateSession: true})
			if err != nil {
				t.Fatal(err)
			}
			for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatal(err)
				}
			}
			authors := map[string]bool{}
			for ev, err := range r.Run(t.Context(), "u", "s", resumeContent("b", workflow.WorkflowInputFunctionCallName, "approved"), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("resume error: %v", err)
				}
				authors[ev.Author] = true
			}
			if !authors["d"] {
				t.Error("resume did not reach downstream node d")
			}
			if authors["other"] {
				t.Error("resume re-ran the sibling other")
			}
			if tc.withAfter && !authors["after"] {
				t.Error("resume did not run the sub-agent after the workflow")
			}
		})
	}
}

// pausedWorkflow returns a graph workflow whose node ask asks for input and
// whose node done runs after the answer.
func pausedWorkflow(t *testing.T, name, ask, done string) agent.Agent {
	t.Helper()
	a, d := joinResumeAgent(t, ask, "ASK", true), joinResumeAgent(t, done, "DONE", false)
	an, dn := joinResumeAgentNode(t, a), joinResumeAgentNode(t, d)
	wf, err := workflowagent.New(workflowagent.Config{
		Name: name, SubAgents: []agent.Agent{a, d},
		Edges: []workflow.Edge{{From: workflow.Start, To: an}, {From: an, To: dn}},
	})
	if err != nil {
		t.Fatal(err)
	}
	return wf
}

// customAgent returns an agent that runs emit each time it runs and counts the
// runs in *runs.
func customAgent(t *testing.T, name string, runs *atomic.Int32, emit func(agent.InvocationContext, *session.Event)) agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{Name: name, Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			runs.Add(1)
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Content = genai.NewContentFromText(name, genai.RoleModel)
			if emit != nil {
				emit(ctx, ev)
			}
			yield(ev, nil)
		}
	}})
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func mustSequential(t *testing.T, name string, subAgents ...agent.Agent) agent.Agent {
	t.Helper()
	a, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: name, SubAgents: subAgents}})
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func mustParallel(t *testing.T, name string, subAgents ...agent.Agent) agent.Agent {
	t.Helper()
	a, err := parallelagent.New(parallelagent.Config{AgentConfig: agent.Config{Name: name, SubAgents: subAgents}})
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func mustLoop(t *testing.T, name string, maxIterations uint, subAgents ...agent.Agent) agent.Agent {
	t.Helper()
	a, err := loopagent.New(loopagent.Config{AgentConfig: agent.Config{Name: name, SubAgents: subAgents}, MaxIterations: maxIterations})
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// runResumeTurn runs a first turn and then a turn with msg, and returns how
// many events each author yielded on the second turn. onResume runs between
// the two.
func runResumeTurn(t *testing.T, root agent.Agent, msg *genai.Content, onResume func()) (map[string]int, error) {
	t.Helper()
	r, err := runner.New(runner.Config{AppName: "repro", Agent: root, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("first turn: %v", err)
		}
	}
	if onResume != nil {
		onResume()
	}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	authors := map[string]int{}
	for ev, err := range r.Run(ctx, "u", "s", msg, agent.RunConfig{}) {
		if err != nil {
			return authors, err
		}
		authors[ev.Author]++
	}
	return authors, nil
}

// TestRun_FunctionResponseAfterSecondPauseInLoop checks a re-entry node that
// pauses once per pass of a loop. The answer to its first pause is used up by
// the pass that got it. Sent again while the node waits on its second pause, it
// must not rerun the node, and the answer to the second pause must be the one
// the node gets.
//
// With one ID for both pauses a repeated answer cannot be told from the second
// answer, and the last answer won before this change too. That case is here to
// check that the pause is opened again once its first answer is used up, or the
// second answer would resume nothing.
//
// In the self loop case the node routes straight back to itself, so the next
// pass starts before the completion of the first one is recorded.
func TestRun_FunctionResponseAfterSecondPauseInLoop(t *testing.T) {
	tests := []struct {
		name        string
		interruptID func(pass int) string
		// repeatFirst sends the first answer again during the second pause.
		// With one ID for both pauses it would be the second answer.
		repeatFirst bool
		// selfLoop has ask route back to itself instead of through count.
		// ask then counts its passes itself.
		selfLoop bool
	}{
		{name: "new id per pause", interruptID: func(pass int) string { return "ask-" + strconv.Itoa(pass) }, repeatFirst: true},
		{name: "same id", interruptID: func(int) string { return "ask" }},
		{name: "self loop", interruptID: func(pass int) string { return "ask-" + strconv.Itoa(pass) }, repeatFirst: true, selfLoop: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			passes, runs := 0, 0
			var answers []any
			count := workflow.NewFunctionNode("count", func(agent.Context, any) (int, error) {
				passes++
				return passes, nil
			}, workflow.NodeConfig{})
			ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
				runs++
				pass := passes
				if !tc.selfLoop {
					pass = in.(int)
				}
				reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: tc.interruptID(pass)})
				if err != nil {
					return nil, err
				}
				answers = append(answers, reply)
				if tc.selfLoop && reply == "again" {
					passes++
				}
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Routes = []string{reply.(string)}
				ev.Output = reply
				return nil, emit(ev)
			}, workflow.NodeConfig{RerunOnResume: new(true)})
			edges := []workflow.Edge{
				{From: workflow.Start, To: count},
				{From: count, To: ask},
				{From: ask, To: count, Route: workflow.StringRoute("again")},
			}
			if tc.selfLoop {
				passes = 1
				edges = []workflow.Edge{
					{From: workflow.Start, To: ask},
					{From: ask, To: ask, Route: workflow.StringRoute("again")},
				}
			}
			wf, err := workflowagent.New(workflowagent.Config{Name: "wf", Edges: edges})
			if err != nil {
				t.Fatal(err)
			}
			r, err := runner.New(runner.Config{AppName: "repro", Agent: wf, SessionService: session.InMemoryService(), AutoCreateSession: true})
			if err != nil {
				t.Fatal(err)
			}
			run := func(msg *genai.Content) error {
				for _, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
					if err != nil {
						return err
					}
				}
				return nil
			}
			answer := func(pass int, reply string) *genai.Content {
				return resumeContent(tc.interruptID(pass), workflow.WorkflowInputFunctionCallName, reply)
			}

			if err := run(genai.NewContentFromText("start", genai.RoleUser)); err != nil {
				t.Fatalf("first turn: %v", err)
			}
			if err := run(answer(1, "again")); err != nil {
				t.Fatalf("answer to the first pause: %v", err)
			}
			if tc.repeatFirst {
				before := runs
				if err := run(answer(1, "again")); !errors.Is(err, workflow.ErrNothingToResume) || runs != before {
					t.Errorf("repeated answer to the first pause: error %v, ask ran %d more times, want ErrNothingToResume and no rerun", err, runs-before)
				}
			}
			if err := run(answer(2, "stop")); err != nil {
				t.Fatalf("answer to the second pause: %v", err)
			}
			if want := []any{"again", "stop"}; !slices.Equal(answers, want) {
				t.Errorf("ask got the answers %v, want %v", answers, want)
			}
		})
	}
}

// TestRun_FunctionResponseKeepsAnswersUntilNodeCompletes checks a re-entry node
// that asks two questions in a row and emits output in between. Output does not
// end the activation, so the first answer still belongs to it. After the second
// answer the node must get both and finish, without asking the first question
// again.
func TestRun_FunctionResponseKeepsAnswersUntilNodeCompletes(t *testing.T) {
	asked := map[string]int{}
	var got []any
	ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		request := func(id string) (any, error) {
			if _, ok := ctx.ResumedInput(id); !ok {
				asked[id]++
			}
			return workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: id})
		}
		name, err := request("name")
		if err != nil {
			return nil, err
		}
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = name
		if err := emit(ev); err != nil {
			return nil, err
		}
		confirmed, err := request("confirm")
		if err != nil {
			return nil, err
		}
		got = []any{name, confirmed}
		return nil, nil
	}, workflow.NodeConfig{RerunOnResume: new(true)})
	wf, err := workflowagent.New(workflowagent.Config{Name: "wf", Edges: []workflow.Edge{{From: workflow.Start, To: ask}}})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "repro", Agent: wf, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, msg := range []*genai.Content{
		genai.NewContentFromText("start", genai.RoleUser),
		resumeContent("name", workflow.WorkflowInputFunctionCallName, "Ada"),
		resumeContent("confirm", workflow.WorkflowInputFunctionCallName, "yes"),
	} {
		for _, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("turn failed: %v", err)
			}
		}
	}
	if want := []any{"Ada", "yes"}; !slices.Equal(got, want) || asked["name"] != 1 || asked["confirm"] != 1 {
		t.Errorf("ask got the answers %v after asking %v times, want %v with each question asked once", got, asked, want)
	}
}

// TestRun_FunctionResponseRetriesFailedNodeWithItsAnswer checks a re-entry node
// that gets its answer, emits output and then fails. The answer was not used up
// by a completed activation, so sending it again must retry the node with it.
func TestRun_FunctionResponseRetriesFailedNodeWithItsAnswer(t *testing.T) {
	runs := 0
	var got any
	ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "ask"})
		if err != nil {
			return nil, err
		}
		runs++
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Output = reply
		if err := emit(ev); err != nil {
			return nil, err
		}
		if runs == 1 {
			return nil, errors.New("scripted failure")
		}
		got = reply
		return nil, nil
	}, workflow.NodeConfig{RerunOnResume: new(true)})
	wf, err := workflowagent.New(workflowagent.Config{Name: "wf", Edges: []workflow.Edge{{From: workflow.Start, To: ask}}})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "repro", Agent: wf, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}
	run := func(msg *genai.Content) error {
		for _, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
			if err != nil {
				return err
			}
		}
		return nil
	}
	answer := resumeContent("ask", workflow.WorkflowInputFunctionCallName, "yes")
	if err := run(genai.NewContentFromText("start", genai.RoleUser)); err != nil {
		t.Fatalf("first turn: %v", err)
	}
	if err := run(answer); err == nil {
		t.Fatal("the turn in which the node fails returned no error")
	}
	if err := run(answer); err != nil || got != "yes" {
		t.Errorf("answer sent again after the failure: error %v, ask finished with %v, want no error and yes", err, got)
	}
}

// TestRun_FunctionResponseNarrowsOnlyFirstLoopPass checks that a composite
// narrows to the workflow on the first pass of an enclosing loop only: every
// later pass runs its full list.
func TestRun_FunctionResponseNarrowsOnlyFirstLoopPass(t *testing.T) {
	tests := []struct {
		name    string
		newRoot func(t *testing.T, other, wf agent.Agent) agent.Agent
	}{
		{"loop", func(t *testing.T, other, wf agent.Agent) agent.Agent {
			return mustLoop(t, "root", 2, other, wf)
		}},
		{"sequential inside loop", func(t *testing.T, other, wf agent.Agent) agent.Agent {
			return mustLoop(t, "root", 2, mustSequential(t, "inner", other, wf))
		}},
		{"parallel inside loop", func(t *testing.T, other, wf agent.Agent) agent.Agent {
			return mustLoop(t, "root", 2, mustParallel(t, "inner", other, wf))
		}},
		{"loop inside loop", func(t *testing.T, other, wf agent.Agent) agent.Agent {
			return mustLoop(t, "root", 2, mustLoop(t, "inner", 1, other, wf))
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var runs atomic.Int32
			other := customAgent(t, "other", &runs, nil)
			root := tc.newRoot(t, other, pausedWorkflow(t, "wf", "b", "d"))
			authors, err := runResumeTurn(t, root, resumeContent("b", workflow.WorkflowInputFunctionCallName, "approved"), func() { runs.Store(0) })
			if err != nil {
				t.Fatalf("resume error: %v", err)
			}
			if authors["d"] == 0 {
				t.Errorf("resume did not reach downstream node d, authors = %v", authors)
			}
			if got := runs.Load(); got != 1 {
				t.Errorf("other ran %d times on the resume turn, want 1 (second pass only)", got)
			}
		})
	}
}

// TestRun_FunctionResponseEscalatorInLoopTerminates checks that an unbounded
// loop ends on the resume turn when the sub-agent that escalates sits ahead of
// the workflow. Skipping it on every pass would spin until the context ends.
func TestRun_FunctionResponseEscalatorInLoopTerminates(t *testing.T) {
	var runs atomic.Int32
	esc := customAgent(t, "esc", &runs, func(ctx agent.InvocationContext, ev *session.Event) {
		events := ctx.Session().Events()
		for i := range events.Len() {
			if a := events.At(i).Author; a == "b" || a == "d" {
				ev.Actions.Escalate = true
			}
		}
	})
	root := mustLoop(t, "root", 0, mustSequential(t, "inner", esc, pausedWorkflow(t, "wf", "b", "d")))
	authors, err := runResumeTurn(t, root, resumeContent("b", workflow.WorkflowInputFunctionCallName, "approved"), nil)
	if err != nil {
		t.Fatalf("resume did not terminate: authors = %v, err = %v", authors, err)
	}
	if authors["d"] == 0 {
		t.Errorf("resume did not reach downstream node d, authors = %v", authors)
	}
}

// TestRun_FunctionResponsesSelectEveryCaller checks that every response in the
// message selects a sub-agent, whatever order the parts arrive in.
func TestRun_FunctionResponsesSelectEveryCaller(t *testing.T) {
	const externalCallID = "external-call"
	externalCall := func(_ agent.InvocationContext, ev *session.Event) {
		ev.Content = &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: externalCallID, Name: "external"}}}}
	}
	askA := resumeContent("a", workflow.WorkflowInputFunctionCallName, "approved").Parts[0]
	askB := resumeContent("b", workflow.WorkflowInputFunctionCallName, "approved").Parts[0]
	answerExternal := resumeContent(externalCallID, "external", "approved").Parts[0]

	tests := []struct {
		name    string
		newRoot func(t *testing.T, wfA, wfB, other, caller agent.Agent) agent.Agent
		parts   []*genai.Part
		wantRan []string
		// wantOther is how many times the sibling other runs on the resume turn.
		wantOther int32
	}{
		{
			name: "parallel resumes both workflows, not the sibling",
			newRoot: func(t *testing.T, wfA, wfB, other, _ agent.Agent) agent.Agent {
				return mustParallel(t, "root", wfA, other, wfB)
			},
			parts:   []*genai.Part{askA, askB},
			wantRan: []string{"c", "d"},
		},
		{
			name: "parallel, parts in reverse order",
			newRoot: func(t *testing.T, wfA, wfB, other, _ agent.Agent) agent.Agent {
				return mustParallel(t, "root", wfA, other, wfB)
			},
			parts:   []*genai.Part{askB, askA},
			wantRan: []string{"c", "d"},
		},
		{
			name: "sequential starts from the lowest index",
			newRoot: func(t *testing.T, wfA, wfB, other, _ agent.Agent) agent.Agent {
				return mustSequential(t, "root", other, wfA, wfB)
			},
			parts:   []*genai.Part{askB, askA},
			wantRan: []string{"c", "d"},
		},
		{
			name: "loop starts from the lowest index",
			newRoot: func(t *testing.T, wfA, wfB, other, _ agent.Agent) agent.Agent {
				return mustLoop(t, "root", 1, other, wfA, wfB)
			},
			parts:   []*genai.Part{askB, askA},
			wantRan: []string{"c", "d"},
		},
		{
			name: "parallel of sequences narrows inside each",
			newRoot: func(t *testing.T, wfA, wfB, other, _ agent.Agent) agent.Agent {
				return mustParallel(t, "root", mustSequential(t, "seqA", other, wfA), wfB)
			},
			parts:   []*genai.Part{askA, askB},
			wantRan: []string{"c", "d"},
		},
		{
			name: "parallel also runs a sub-agent outside a graph that gets a response",
			newRoot: func(t *testing.T, wfA, _, other, caller agent.Agent) agent.Agent {
				return mustParallel(t, "root", wfA, other, caller)
			},
			parts:   []*genai.Part{askA, answerExternal},
			wantRan: []string{"c", "caller"},
		},
		{
			name: "no narrowing without a caller in a graph",
			newRoot: func(t *testing.T, _, _, other, caller agent.Agent) agent.Agent {
				return mustParallel(t, "root", other, caller)
			},
			parts:     []*genai.Part{resumeContent("unknown-call", "external", "approved").Parts[0], answerExternal},
			wantRan:   []string{"caller"},
			wantOther: 1,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var otherRuns, callerRuns atomic.Int32
			other := customAgent(t, "other", &otherRuns, nil)
			caller := customAgent(t, "caller", &callerRuns, externalCall)
			root := tc.newRoot(t, pausedWorkflow(t, "wfA", "a", "c"), pausedWorkflow(t, "wfB", "b", "d"), other, caller)
			msg := &genai.Content{Role: genai.RoleUser, Parts: tc.parts}
			authors, err := runResumeTurn(t, root, msg, func() { otherRuns.Store(0) })
			if err != nil {
				t.Fatalf("resume error: %v, authors = %v", err, authors)
			}
			for _, name := range tc.wantRan {
				if authors[name] == 0 {
					t.Errorf("%s did not run on the resume turn, authors = %v", name, authors)
				}
			}
			if got := otherRuns.Load(); got != tc.wantOther {
				t.Errorf("sibling other ran %d times on the resume turn, want %d", got, tc.wantOther)
			}
		})
	}
}

// TestRun_FunctionResponseReachesLLMAgentAfterWorkflow checks that an LLM agent
// after a graph workflow runs on the resume turn and sees the user's answer as
// context, whether or not the workflow's last node emits content.
func TestRun_FunctionResponseReachesLLMAgentAfterWorkflow(t *testing.T) {
	for _, silent := range []bool{true, false} {
		t.Run(map[bool]string{true: "last node emits no content", false: "last node emits content"}[silent], func(t *testing.T) {
			var runs atomic.Int32
			last := customAgent(t, "last", &runs, func(_ agent.InvocationContext, ev *session.Event) {
				if silent {
					ev.Content = nil
				}
			})
			b := joinResumeAgent(t, "b", "B", true)
			bn, ln := joinResumeAgentNode(t, b), joinResumeAgentNode(t, last)
			wf, err := workflowagent.New(workflowagent.Config{
				Name: "wf", SubAgents: []agent.Agent{b, last},
				Edges: []workflow.Edge{{From: workflow.Start, To: bn}, {From: bn, To: ln}},
			})
			if err != nil {
				t.Fatal(err)
			}
			afterModel := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromText("first", genai.RoleModel), genai.NewContentFromText("second", genai.RoleModel),
			}}
			after, err := llmagent.New(llmagent.Config{Name: "after", Model: afterModel})
			if err != nil {
				t.Fatal(err)
			}
			authors, err := runResumeTurn(t, mustSequential(t, "root", wf, after), resumeContent("b", workflow.WorkflowInputFunctionCallName, "approved"), nil)
			if err != nil {
				t.Fatalf("resume error: %v, authors = %v", err, authors)
			}
			if authors["after"] == 0 {
				t.Fatalf("after did not run on the resume turn, authors = %v", authors)
			}
			req := afterModel.Requests[len(afterModel.Requests)-1]
			texts := contentTexts(req.Contents)
			if !slices.ContainsFunc(texts, func(s string) bool { return strings.Contains(s, "approved") }) {
				t.Errorf("after's request does not carry the user's answer, texts = %q", texts)
			}
		})
	}
}

func contentTexts(contents []*genai.Content) []string {
	var texts []string
	for _, c := range contents {
		for _, p := range c.Parts {
			if p.Text != "" {
				texts = append(texts, p.Text)
			}
		}
	}
	return texts
}

// TestRun_ReEntryRetryPreservesResumedInputsAndConsumesOnReplay verifies the
// session-backed Runner path for a resumed re-entry node that retries after a
// transient error: the retry sees the resumed input and completes without
// re-prompting, the successor does not inherit the resumed input, and replaying
// the same answer on a later turn yields workflow.ErrNothingToResume because
// ReconstructRunState observes the completion marker.
func TestRun_ReEntryRetryPreservesResumedInputsAndConsumesOnReplay(t *testing.T) {
	var resumeAttempts, downstreamRuns atomic.Int32
	var downstreamSawResumed atomic.Bool
	var downstreamMatched atomic.Bool

	ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{
			InterruptID: "approval",
			Message:     "Please approve",
		})
		if err != nil {
			return nil, err
		}
		if resumeAttempts.Add(1) == 1 {
			return nil, errors.New("transient failure after approval")
		}
		return fmt.Sprintf("done:%v", reply), nil
	}, workflow.NodeConfig{
		RerunOnResume: new(true),
		RetryConfig: &workflow.RetryConfig{
			MaxAttempts:   3,
			InitialDelay:  time.Millisecond,
			BackoffFactor: 1.0,
			ShouldRetry:   func(error) bool { return true },
		},
	})
	downstream := workflow.NewFunctionNode("downstream", func(ctx agent.Context, in any) (any, error) {
		downstreamRuns.Add(1)
		if _, ok := ctx.ResumedInput("approval"); ok {
			downstreamSawResumed.Store(true)
		}
		if in == "done:approved" {
			downstreamMatched.Store(true)
		}
		return in, nil
	}, workflow.NodeConfig{})

	wfAgent, err := workflowagent.New(workflowagent.Config{
		Name: "retry_reentry_wf",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: ask},
			{From: ask, To: downstream},
		},
	})
	if err != nil {
		t.Fatalf("workflowagent.New: %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             wfAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	runTurn := func(msg *genai.Content) (int, error) {
		var prompts int
		for ev, err := range r.Run(t.Context(), "u", "s1", msg, agent.RunConfig{}) {
			if err != nil {
				return prompts, err
			}
			if ev != nil && ev.RequestedInput != nil && ev.RequestedInput.InterruptID == "approval" {
				prompts++
			}
		}
		return prompts, nil
	}

	// Turn 1: initial run pauses for approval.
	prompts, err := runTurn(genai.NewContentFromText("start", genai.RoleUser))
	if err != nil {
		t.Fatalf("turn 1 error: %v", err)
	}
	if prompts != 1 {
		t.Fatalf("turn 1 prompt count = %d, want 1", prompts)
	}

	// Turn 2: answer resumes ask, attempt 1 fails transiently, attempt 2 succeeds.
	reply := resumeContent("approval", workflow.WorkflowInputFunctionCallName, "approved")
	prompts, err = runTurn(reply)
	if err != nil {
		t.Fatalf("turn 2 error: %v", err)
	}
	if prompts != 0 {
		t.Fatalf("turn 2 re-prompted %d time(s), want 0", prompts)
	}
	if got := resumeAttempts.Load(); got != 2 {
		t.Errorf("ask resume attempts = %d, want 2", got)
	}
	if got := downstreamRuns.Load(); got != 1 {
		t.Errorf("downstream runs = %d, want 1", got)
	}
	if !downstreamMatched.Load() {
		t.Error("downstream did not receive expected output")
	}
	if downstreamSawResumed.Load() {
		t.Error("downstream inherited asker's resumed input")
	}

	// Turn 3: replaying the consumed answer must return ErrNothingToResume.
	_, err = runTurn(reply)
	if !errors.Is(err, workflow.ErrNothingToResume) {
		t.Errorf("turn 3 replay error = %v, want ErrNothingToResume", err)
	}
	if got := resumeAttempts.Load(); got != 2 {
		t.Errorf("ask resume attempts after replay = %d, want 2", got)
	}
	if got := downstreamRuns.Load(); got != 1 {
		t.Errorf("downstream runs after replay = %d, want 1", got)
	}
}

// TestRun_HandoffLoopBackRetryDoesNotReuseStaleResumedInputs checks that when a
// handoff node completes on resume and a downstream node routes back to it as a
// fresh activation, a transient retry of the loop-back activation does not
// inherit the node's stale ResumedInputs from the first visit.
func TestRun_HandoffLoopBackRetryDoesNotReuseStaleResumedInputs(t *testing.T) {
	var calls, loopBackAttempt, checkCount atomic.Int32

	ask := workflow.NewEmittingFunctionNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		c := calls.Add(1)
		if c >= 2 && loopBackAttempt.Add(1) == 1 {
			return nil, errors.New("transient error on loop-back")
		}
		return workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{
			InterruptID: "approval",
			Message:     fmt.Sprintf("Approve call %d?", c),
		})
	}, workflow.NodeConfig{
		RetryConfig: &workflow.RetryConfig{
			MaxAttempts:   3,
			InitialDelay:  time.Millisecond,
			BackoffFactor: 1.0,
			ShouldRetry:   func(error) bool { return true },
		},
	})
	check := workflow.NewEmittingFunctionNode("check", func(_ agent.Context, in any, emit func(*session.Event) error) (any, error) {
		if checkCount.Add(1) == 1 {
			if err := emit(&session.Event{Routes: []string{"again"}}); err != nil {
				return nil, err
			}
		}
		return in, nil
	}, workflow.NodeConfig{})

	wfAgent, err := workflowagent.New(workflowagent.Config{
		Name: "loop_wf",
		Edges: []workflow.Edge{
			{From: workflow.Start, To: ask},
			{From: ask, To: check},
			{From: check, To: ask, Route: workflow.StringRoute("again")},
		},
	})
	if err != nil {
		t.Fatalf("workflowagent.New: %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             wfAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}

	for _, err := range r.Run(t.Context(), "u", "s1", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("turn 1: %v", err)
		}
	}
	reply := resumeContent("approval", workflow.WorkflowInputFunctionCallName, "approved-item-1")
	prompts := 0
	for ev, err := range r.Run(t.Context(), "u", "s1", reply, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("turn 2: %v", err)
		}
		if ev != nil && ev.RequestedInput != nil && ev.RequestedInput.InterruptID == "approval" {
			prompts++
		}
	}
	if prompts != 1 || checkCount.Load() != 1 || loopBackAttempt.Load() != 2 {
		t.Fatalf("visit 2 auto-approved without prompting: prompts=%d checkCount=%d loopBackAttempts=%d, want 1, 1, and 2",
			prompts, checkCount.Load(), loopBackAttempt.Load())
	}
}
