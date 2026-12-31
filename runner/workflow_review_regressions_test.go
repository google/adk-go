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
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

func TestRunner_WorkflowHITL_NormalizedReentryResponse(t *testing.T) {
	for _, tc := range []struct {
		name     string
		response map[string]any
		schema   *jsonschema.Schema
		want     any
	}{
		{name: "result", response: map[string]any{"result": "approved"}, want: "approved"},
		{name: "result_with_schema", response: map[string]any{"result": "approved"}, schema: &jsonschema.Schema{Type: "string"}, want: "approved"},
		{name: "json_payload", response: map[string]any{"payload": "42"}, want: float64(42)},
		{name: "business_map", response: map[string]any{"result": "approved", "other": true}, want: map[string]any{"result": "approved", "other": true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			ask := workflow.NewDynamicNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
				calls.Add(1)
				answer, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "approval", Message: "approve", ResponseSchema: tc.schema})
				if err == nil && !reflect.DeepEqual(answer, tc.want) {
					t.Error("re-entry received a response with the wrong shape")
				}
				return answer, err
			}, workflow.NodeConfig{})
			r := newJoinResumeRunner(t, []workflow.Edge{{From: workflow.Start, To: ask}})
			for _, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatal("initial run failed")
				}
			}
			msg := genai.NewContentFromFunctionResponse(workflow.WorkflowInputFunctionCallName, tc.response, genai.RoleUser)
			msg.Parts[0].FunctionResponse.ID = "approval"
			for _, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
				if err != nil {
					t.Fatal("normalized response failed to resume")
				}
			}
			if calls.Load() != 2 {
				t.Fatal("asker did not re-enter")
			}
		})
	}
}

func TestRunner_WorkflowHITL_DelegatedOutputAfterInterrupt(t *testing.T) {
	var calls, downstreamCalls atomic.Int32
	raised := make(chan struct{})
	compute := workflow.NewFunctionNode("compute", func(agent.Context, any) (string, error) { return "computed", nil }, workflow.NodeConfig{})
	ask := workflow.NewDynamicNode("ask", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		return workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "approval", Message: "approve"})
	}, workflow.NodeConfig{})
	p := workflow.NewDynamicNode("p", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
		calls.Add(1)
		askDone := make(chan error, 1)
		go func() {
			_, err := workflow.RunNode[any](ctx, ask, in)
			askDone <- err
		}()
		select {
		case <-raised:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
		if _, err := workflow.RunNode[string](ctx, compute, in, workflow.WithUseAsOutput()); err != nil {
			return nil, err
		}
		if err := <-askDone; err != nil {
			return nil, err
		}
		return nil, nil
	}, workflow.NodeConfig{})
	d := workflow.NewFunctionNode("d", func(agent.Context, any) (string, error) {
		downstreamCalls.Add(1)
		return "done", nil
	}, workflow.NodeConfig{})
	r := newJoinResumeRunner(t, []workflow.Edge{{From: workflow.Start, To: p}, {From: p, To: d}})
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("initial run failed")
		}
		if ev.RequestedInput != nil {
			close(raised)
		}
	}
	msg := resumeContent("approval", workflow.WorkflowInputFunctionCallName, "approved")
	for _, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatal("delegated output prevented re-entry")
		}
	}
	if calls.Load() != 2 || downstreamCalls.Load() != 1 {
		t.Fatal("resume did not execute the parent and its successor")
	}
	for _, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
		if err != nil && !errors.Is(err, workflow.ErrNothingToResume) {
			t.Fatal("duplicate resume returned an unexpected error")
		}
	}
	if calls.Load() != 2 || downstreamCalls.Load() != 1 {
		t.Fatal("duplicate answer repeated completed work")
	}
}

func TestRunner_WorkflowHITL_CachedDelegationAcrossResume(t *testing.T) {
	compute := workflow.NewFunctionNode("compute", func(agent.Context, any) (string, error) { return "computed", nil }, workflow.NodeConfig{})
	p := workflow.NewDynamicNode("p", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
		if _, err := workflow.RunNode[string](ctx, compute, in, workflow.WithUseAsOutput()); err != nil {
			return nil, err
		}
		if _, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "p1", Message: "approve"}); err != nil {
			return nil, err
		}
		_, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "p2", Message: "approve 2"})
		return nil, err
	}, workflow.NodeConfig{})
	b := joinResumeAgent(t, "b", "B", true)
	bn := joinResumeAgentNode(t, b)
	join := workflow.NewJoinNode("join")
	r := newJoinResumeRunner(t, []workflow.Edge{{From: workflow.Start, To: p}, {From: workflow.Start, To: bn}, {From: p, To: join}, {From: bn, To: join}}, b)
	for _, err := range r.Run(t.Context(), "u", "review-delegation", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("workflow execution failed")
		}
	}
	for _, err := range r.Run(t.Context(), "u", "review-delegation", resumeContent("p1", workflow.WorkflowInputFunctionCallName, "approved P"), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("workflow execution failed")
		}
	}
	for _, err := range r.Run(t.Context(), "u", "review-delegation", resumeContent("p2", workflow.WorkflowInputFunctionCallName, "approved P2"), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("workflow execution failed")
		}
	}
	var sawJoin bool
	for ev, err := range r.Run(t.Context(), "u", "review-delegation", resumeContent("b", workflow.WorkflowInputFunctionCallName, "approved B"), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("workflow execution failed")
		}
		if out, ok := ev.Output.(map[string]any); ok {
			sawJoin = true
			if !reflect.DeepEqual(out, map[string]any{"p": "computed", "b": "approved B"}) {
				t.Fatal("join lost the cached delegated result")
			}
		}
	}
	if !sawJoin {
		t.Fatal("join not emitted")
	}
}

func TestRunner_WorkflowHITL_NestedCachedDelegationAcrossResume(t *testing.T) {
	compute := workflow.NewFunctionNode("compute", func(agent.Context, any) (string, error) { return "computed", nil }, workflow.NodeConfig{})
	mid := workflow.NewDynamicNode("mid", func(ctx agent.Context, in any, emit func(*session.Event) error) (any, error) {
		if _, err := workflow.RunNode[string](ctx, compute, in, workflow.WithUseAsOutput()); err != nil {
			return nil, err
		}
		if _, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "p1", Message: "approve"}); err != nil {
			return nil, err
		}
		_, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{InterruptID: "p2", Message: "approve 2"})
		return nil, err
	}, workflow.NodeConfig{})
	p := workflow.NewDynamicNode("p", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
		return workflow.RunNode[any](ctx, mid, in, workflow.WithUseAsOutput())
	}, workflow.NodeConfig{})
	b := joinResumeAgent(t, "b", "B", true)
	bn := joinResumeAgentNode(t, b)
	join := workflow.NewJoinNode("join")
	r := newJoinResumeRunner(t, []workflow.Edge{{From: workflow.Start, To: p}, {From: workflow.Start, To: bn}, {From: p, To: join}, {From: bn, To: join}}, b)
	for _, err := range r.Run(t.Context(), "u", "review-delegation", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("workflow execution failed")
		}
	}
	for _, err := range r.Run(t.Context(), "u", "review-delegation", resumeContent("p1", workflow.WorkflowInputFunctionCallName, "approved P"), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("workflow execution failed")
		}
	}
	for _, err := range r.Run(t.Context(), "u", "review-delegation", resumeContent("p2", workflow.WorkflowInputFunctionCallName, "approved P2"), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("workflow execution failed")
		}
	}
	var sawJoin bool
	for ev, err := range r.Run(t.Context(), "u", "review-delegation", resumeContent("b", workflow.WorkflowInputFunctionCallName, "approved B"), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("workflow execution failed")
		}
		if out, ok := ev.Output.(map[string]any); ok {
			sawJoin = true
			if !reflect.DeepEqual(out, map[string]any{"p": "computed", "b": "approved B"}) {
				t.Fatal("join lost the nested delegated result")
			}
		}
	}
	if !sawJoin {
		t.Fatal("join not emitted")
	}
}

func TestRunner_WorkflowRetryPreservesCompletedChild(t *testing.T) {
	for _, tc := range []struct {
		name         string
		nested       bool
		childFailure bool
		workflowNode bool
		emitError    bool
	}{
		{name: "direct"},
		{name: "nested", nested: true},
		{name: "nested_body_failure", nested: true, childFailure: true},
		{name: "workflow_node_body_failure", nested: true, childFailure: true, workflowNode: true},
		{name: "direct_pre_child_error", emitError: true},
		{name: "nested_body_failure_ancestor_error", nested: true, childFailure: true, emitError: true},
		{name: "workflow_node_body_failure_ancestor_error", nested: true, childFailure: true, workflowNode: true, emitError: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var chargeCalls, parentCalls, childCalls atomic.Int32
			failure := errors.New("scripted body failure")
			var charge workflow.Node = workflow.NewFunctionNode("charge", func(agent.Context, any) (string, error) {
				chargeCalls.Add(1)
				return "charged", nil
			}, workflow.NodeConfig{})
			if tc.workflowNode {
				compute := charge
				// WorkflowNode strips ordinary child outputs. A delegated
				// completion keeps the replay evidence in existing metadata.
				charge = workflow.NewDynamicNode("charge", func(ctx agent.Context, in any, _ func(*session.Event) error) (any, error) {
					return workflow.RunNode[string](ctx, compute, in, workflow.WithUseAsOutput())
				}, workflow.NodeConfig{})
			}
			midStarted := make(chan struct{})
			progressSent := make(chan error, 1)
			child := charge
			if tc.nested {
				child = workflow.NewDynamicNode("mid", func(ctx agent.Context, in any, _ func(*session.Event) error) (string, error) {
					if tc.emitError && parentCalls.Load() == 2 {
						close(midStarted)
						select {
						case err := <-progressSent:
							if err != nil {
								return "", err
							}
						case <-time.After(5 * time.Second):
							return "", errors.New("ancestor emit timed out")
						}
					}
					out, err := workflow.RunNode[string](ctx, charge, in, workflow.WithRunID("charge"))
					if err != nil {
						return "", err
					}
					if childCalls.Add(1) == 1 && tc.childFailure {
						return "", failure
					}
					return out, nil
				}, workflow.NodeConfig{})
			}
			if tc.workflowNode {
				var err error
				child, err = workflow.NewWorkflowNode("inner", []workflow.Edge{{From: workflow.Start, To: child}})
				if err != nil {
					t.Fatal("nested workflow construction failed")
				}
			}
			p := workflow.NewDynamicNode("p", func(ctx agent.Context, in any, emit func(*session.Event) error) (string, error) {
				if parentCalls.Add(1) == 2 && tc.emitError {
					progress := session.NewEvent(ctx, ctx.InvocationID())
					progress.ErrorCode = "transient"
					if tc.nested {
						// Persist the ancestor error after mid starts but before it calls charge.
						go func() {
							select {
							case <-midStarted:
								progressSent <- emit(progress)
							case <-ctx.Done():
							case <-time.After(5 * time.Second):
							}
						}()
					} else if err := emit(progress); err != nil {
						return "", err
					}
				}
				out, err := workflow.RunNode[string](ctx, child, in, workflow.WithRunID("charge"))
				if err != nil {
					return "", err
				}
				if parentCalls.Load() == 1 && !tc.childFailure {
					return "", failure
				}
				return out, nil
			}, workflow.NodeConfig{RetryConfig: &workflow.RetryConfig{MaxAttempts: 2}})
			r := newJoinResumeRunner(t, []workflow.Edge{{From: workflow.Start, To: p}})
			var completed bool
			for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatal("runner did not recover the parent failure")
				}
				if ev.Output == "charged" && ev.NodeInfo != nil && ev.NodeInfo.Path == "root@1/p@1" {
					completed = true
				}
			}
			if !completed || parentCalls.Load() != 2 || chargeCalls.Load() != 1 {
				t.Fatalf("parent retry repeated a completed child or lost its result (completed=%v, parent=%d, charge=%d, child=%d)", completed, parentCalls.Load(), chargeCalls.Load(), childCalls.Load())
			}
		})
	}
}

func TestRunner_WorkflowRetryReplacesRecoveredChildFailures(t *testing.T) {
	var leafCalls, midCalls, parentCalls atomic.Int32
	leafFailure := errors.New("scripted leaf failure")
	bodyFailure := errors.New("scripted middle body failure")
	leaf := workflow.NewFunctionNode("leaf", func(agent.Context, any) (string, error) {
		if leafCalls.Add(1) == 1 {
			return "", leafFailure
		}
		return "charged", nil
	}, workflow.NodeConfig{})
	mid := workflow.NewDynamicNode("mid", func(ctx agent.Context, in any, _ func(*session.Event) error) (string, error) {
		call := midCalls.Add(1)
		out, err := workflow.RunNode[string](ctx, leaf, in, workflow.WithRunID("leaf"))
		if err != nil {
			return "", err
		}
		if call == 2 {
			return "", bodyFailure
		}
		return out, nil
	}, workflow.NodeConfig{})
	p := workflow.NewDynamicNode("p", func(ctx agent.Context, in any, _ func(*session.Event) error) (string, error) {
		parentCalls.Add(1)
		out, err := workflow.RunNode[string](ctx, mid, in, workflow.WithRunID("middle"))
		if errors.Is(err, leafFailure) {
			out, err = workflow.RunNode[string](ctx, mid, in, workflow.WithRunID("middle"))
		}
		return out, err
	}, workflow.NodeConfig{RetryConfig: &workflow.RetryConfig{MaxAttempts: 2}})
	r := newJoinResumeRunner(t, []workflow.Edge{{From: workflow.Start, To: p}})
	var completed bool
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("start", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("runner did not recover the nested failures")
		}
		if ev.Output == "charged" && ev.NodeInfo != nil && ev.NodeInfo.Path == "root@1/p@1" {
			completed = true
		}
	}
	if !completed || leafCalls.Load() != 2 || midCalls.Load() != 3 || parentCalls.Load() != 2 {
		t.Fatal("new child inventory retained a recovered leaf's stale failure")
	}
}

func TestRunner_WorkflowLoopDetachedChildNotReplayedOnNextVisit(t *testing.T) {
	var visits, childRuns atomic.Int32
	started, release, done := make(chan struct{}), make(chan struct{}), make(chan error, 1)
	child := workflow.NewFunctionNode("calc", func(ctx agent.Context, in string) (string, error) {
		if childRuns.Add(1) == 1 {
			close(started)
			select {
			case <-release:
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(5 * time.Second):
				return "", errors.New("detached child timed out")
			}
		}
		return in, nil
	}, workflow.NodeConfig{})
	p := workflow.NewDynamicNode("p", func(ctx agent.Context, _ any, emit func(*session.Event) error) (any, error) {
		switch visits.Add(1) {
		case 1:
			go func() {
				_, err := workflow.RunNode[string](ctx, child, "first")
				done <- err
			}()
			select {
			case <-started:
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(5 * time.Second):
				return nil, errors.New("detached child did not start")
			}
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Routes = []string{"again"}
			return nil, emit(ev)
		case 2:
			close(release)
			select {
			case err := <-done:
				if err != nil {
					return nil, err
				}
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(5 * time.Second):
				return nil, errors.New("detached child did not finish")
			}
			return workflow.RunNode[string](ctx, child, "second")
		default:
			return nil, errors.New("unexpected loop visit")
		}
	}, workflow.NodeConfig{})
	r := newJoinResumeRunner(t, []workflow.Edge{
		{From: workflow.Start, To: p},
		{From: p, To: p, Route: workflow.StringRoute("again")},
	})
	var got any
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
		if ev.NodeInfo != nil && ev.NodeInfo.Path == "root@1/p@1" && ev.Output != nil {
			got = ev.Output
		}
	}
	if got != "second" || childRuns.Load() != 2 {
		t.Fatalf("second visit matched=%t childRuns=%d, want true and 2", got == "second", childRuns.Load())
	}
}

func TestRunner_WorkflowFirstActivation_OnEventPluginPreservesReplay(t *testing.T) {
	var childRuns atomic.Int32
	svc := session.InMemoryService()
	child := workflow.NewFunctionNode("charge", func(agent.Context, any) (string, error) {
		childRuns.Add(1)
		return "charged", nil
	}, workflow.NodeConfig{})
	body := workflow.NewDynamicNode("p", func(ctx agent.Context, in any, emit func(*session.Event) error) (string, error) {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.CustomMetadata = map[string]any{"retry_progress": true}
		if err := emit(ev); err != nil {
			return "", err
		}
		return workflow.RunNode[string](ctx, child, in, workflow.WithRunID("charge"))
	}, workflow.NodeConfig{})
	plug, err := plugin.New(plugin.Config{
		Name: "error-decorator",
		BeforeRunCallback: func(ctx agent.InvocationContext) (*genai.Content, error) {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.NodeInfo = &session.NodeInfo{Path: "root@1/p@1/charge@charge"}
			ev.Output = "seeded"
			return nil, svc.AppendEvent(ctx, ctx.Session(), ev)
		},
		OnEventCallback: func(_ agent.InvocationContext, ev *session.Event) (*session.Event, error) {
			if ev.CustomMetadata["retry_progress"] == true {
				ev.ErrorCode = "transient"
			}
			return nil, nil
		},
	})
	if err != nil {
		t.Fatal("plugin construction failed")
	}
	root, err := workflowagent.New(workflowagent.Config{
		Name:  "root",
		Edges: []workflow.Edge{{From: workflow.Start, To: body}},
	})
	if err != nil {
		t.Fatal("workflow agent construction failed")
	}
	r, err := runner.New(runner.Config{
		AppName:           "repro",
		Agent:             root,
		SessionService:    svc,
		AutoCreateSession: true,
		PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{plug}},
	})
	if err != nil {
		t.Fatal("runner construction failed")
	}
	var completed bool
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal("runner failed")
		}
		if ev.Output == "seeded" && ev.NodeInfo != nil && ev.NodeInfo.Path == "root@1/p@1" {
			completed = true
		}
	}
	if got := childRuns.Load(); !completed || got != 0 {
		t.Fatalf("replay completed=%t childRuns=%d, want true and 0", completed, got)
	}
}
