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
	"errors"
	"fmt"
	"reflect"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// A graph loop visits a dynamic node several times in one invocation. Each
// visit must run its own children. A retry or a resume continues a visit, so
// it must replay the children that visit completed, and only those.
func TestRunner_WorkflowLoopIntoDynamicNode(t *testing.T) {
	for _, tc := range []struct {
		name string
		// beforeFirst and beforeSecond run before the two children of a lap.
		beforeFirst, beforeSecond func(ctx agent.Context, emit func(*session.Event) error, lap int) error
		answers                   []string
	}{
		{name: "same_turn"},
		{
			name: "retry_in_second_lap",
			beforeSecond: func() func(agent.Context, func(*session.Event) error, int) error {
				failed := false
				return func(_ agent.Context, _ func(*session.Event) error, lap int) error {
					if lap == 2 && !failed {
						failed = true
						return errors.New("scripted failure")
					}
					return nil
				}
			}(),
		},
		{
			name: "pause_before_the_children",
			beforeFirst: func(ctx agent.Context, emit func(*session.Event) error, lap int) error {
				_, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: fmt.Sprint("lap-", lap), Message: "approve"})
				return err
			},
			answers: []string{"lap-1", "lap-2", "lap-3"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lap := 1
			var childRuns, results []string
			child := workflow.NewFunctionNode("child", func(_ agent.Context, in string) (string, error) {
				childRuns = append(childRuns, in)
				return "result of " + in, nil
			}, workflow.NodeConfig{})
			work := workflow.NewDynamicNode("work", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
				if tc.beforeFirst != nil {
					if err := tc.beforeFirst(ctx, emit, lap); err != nil {
						return nil, err
					}
				}
				first, err := workflow.RunNode[string](ctx, child, fmt.Sprint(lap, "a"))
				if err != nil {
					return nil, err
				}
				if tc.beforeSecond != nil {
					if err := tc.beforeSecond(ctx, emit, lap); err != nil {
						return nil, err
					}
				}
				second, err := workflow.RunNode[string](ctx, child, fmt.Sprint(lap, "b"), workflow.WithRunID("stable"))
				if err != nil {
					return nil, err
				}
				results = append(results, first, second)
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Output = fmt.Sprint("lap ", lap)
				ev.Routes = []string{map[bool]string{false: "again", true: "done"}[lap == 3]}
				lap++
				return nil, emit(ev)
			}, workflow.NodeConfig{RetryConfig: &workflow.RetryConfig{MaxAttempts: 2}})
			end := workflow.NewFunctionNode("end", func(agent.Context, any) (any, error) { return nil, nil }, workflow.NodeConfig{})
			r := newJoinResumeRunner(t, []workflow.Edge{
				{From: workflow.Start, To: work},
				{From: work, To: work, Route: workflow.StringRoute("again")},
				{From: work, To: end, Route: workflow.StringRoute("done")},
			})

			runLoopTurns(t, r, tc.answers...)
			if want := []string{"1a", "1b", "2a", "2b", "3a", "3b"}; !reflect.DeepEqual(childRuns, want) {
				t.Errorf("child ran for %v, want %v", childRuns, want)
			}
			want := []string{"result of 1a", "result of 1b", "result of 2a", "result of 2b", "result of 3a", "result of 3b"}
			if !reflect.DeepEqual(results, want) {
				t.Errorf("work received %v, want %v", results, want)
			}
		})
	}
}

// The loop pauses between two laps, so lap 2 starts on a later turn. It must
// not find the child results of lap 1 in the session.
func TestRunner_WorkflowLoopIntoDynamicNode_PauseBetweenLaps(t *testing.T) {
	var got []string
	child := workflow.NewFunctionNode("child", func(_ agent.Context, in string) (string, error) { return "result of " + in, nil }, workflow.NodeConfig{})
	lap := 1
	work := workflow.NewDynamicNode("work", func(ctx agent.Context, _ any, _ func(*session.Event) error) (any, error) {
		out, err := workflow.RunNode[string](ctx, child, fmt.Sprint("lap ", lap))
		got = append(got, out)
		return nil, err
	}, workflow.NodeConfig{})
	review := workflow.NewDynamicNode("review", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		if _, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: fmt.Sprint("lap-", lap), Message: "again?"}); err != nil {
			return nil, err
		}
		lap++
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Routes = []string{"again"}
		return nil, emit(ev)
	}, workflow.NodeConfig{})
	r := newJoinResumeRunner(t, []workflow.Edge{
		{From: workflow.Start, To: work},
		{From: work, To: review},
		{From: review, To: work, Route: workflow.StringRoute("again")},
	})
	runLoopTurns(t, r, "lap-1", "lap-2")
	if want := []string{"result of lap 1", "result of lap 2", "result of lap 3"}; !reflect.DeepEqual(got, want) {
		t.Errorf("work received %v, want %v", got, want)
	}
}

// Two nodes lead to a dynamic node. Its first visit pauses and its second one
// finishes. The answer continues the first visit, with that visit's results.
func TestRunner_WorkflowDynamicNode_ResumesThePausedVisit(t *testing.T) {
	got := map[string][]string{}
	child := workflow.NewFunctionNode("child", func(_ agent.Context, in string) (string, error) { return "result of " + in, nil }, workflow.NodeConfig{})
	work := workflow.NewDynamicNode("work", func(ctx agent.Context, in string, emit func(*session.Event) error) (any, error) {
		out, err := workflow.RunNode[string](ctx, child, in)
		if err != nil {
			return nil, err
		}
		if in == "first" {
			for _, id := range []string{"budget", "vendor"} {
				if _, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: id, Message: "approve"}); err != nil {
					return nil, err
				}
			}
		}
		got[in] = append(got[in], out)
		return nil, nil
	}, workflow.NodeConfig{})
	source := func(name string) workflow.Node {
		return workflow.NewEmittingFunctionNode(name, func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Output, ev.Routes = name, []string{"work"}
			return nil, emit(ev)
		}, workflow.NodeConfig{})
	}
	first, second := source("first"), source("second")
	r := newJoinResumeRunner(t, []workflow.Edge{
		{From: workflow.Start, To: first},
		{From: first, To: work, Route: workflow.StringRoute("work")},
		{From: first, To: second},
		{From: second, To: work, Route: workflow.StringRoute("work")},
	})
	runLoopTurns(t, r, "budget", "vendor")
	if want := map[string][]string{"first": {"result of first"}, "second": {"result of second"}}; !reflect.DeepEqual(got, want) {
		t.Errorf("work received %v, want %v", got, want)
	}
}

// runLoopTurns starts the workflow and then answers one question per turn.
func runLoopTurns(t *testing.T, r *runner.Runner, answers ...string) {
	t.Helper()
	msgs := []*genai.Content{genai.NewContentFromText("start", genai.RoleUser)}
	for _, id := range answers {
		msgs = append(msgs, resumeContent(id, workflow.WorkflowInputFunctionCallName, "yes"))
	}
	for i, msg := range msgs {
		for _, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("turn %d: %v", i+1, err)
			}
		}
	}
}
