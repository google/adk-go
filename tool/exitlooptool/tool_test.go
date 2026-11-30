// Copyright 2025 Google LLC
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

package exitlooptool_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/exitlooptool"
)

// --- Test Suite ---
func TestExitLoopToolExitsLoopAgent(t *testing.T) {
	// Define the structure for our test cases
	testCases := []struct {
		name          string
		mockResponses []*genai.Content
		maxIterations uint
		want          []*genai.Content
	}{
		{
			name: "ExitLoopToolStopsMidLoop",
			mockResponses: []*genai.Content{
				genai.NewContentFromText("response1", "model"),
				genai.NewContentFromText("response2", "model"),
				genai.NewContentFromFunctionCall("exit_loop", map[string]any{}, "model"),
				genai.NewContentFromText("this should not be processed", "model"),
				genai.NewContentFromText("this should not be processed", "model"),
			},
			maxIterations: 5,
			want: []*genai.Content{
				// Results from first GenerateStream call
				genai.NewContentFromText("response1", "model"),
				genai.NewContentFromText("response2", "model"),
				genai.NewContentFromFunctionCall("exit_loop", map[string]any{}, "model"),
				// Result from the tool execution
				genai.NewContentFromFunctionResponse("exit_loop", map[string]any{"result": nil}, "user"),
			},
		},
		{
			name: "MaxIterationsStopsLoop",
			mockResponses: []*genai.Content{
				// First iteration
				genai.NewContentFromText("iteration 1 response", "model"),
				// Second iteration
				genai.NewContentFromText("iteration 2 response", "model"),
				// This won't be reached
				genai.NewContentFromText("iteration 3 response", "model"),
			},
			maxIterations: 2,
			want: []*genai.Content{
				genai.NewContentFromText("iteration 1 response", "model"),
				genai.NewContentFromText("iteration 2 response", "model"),
			},
		},
		{
			name: "ExitLoopToolStopsImmediately",
			mockResponses: []*genai.Content{
				genai.NewContentFromFunctionCall("exit_loop", map[string]any{}, "model"),
				genai.NewContentFromText("this should not be processed", "model"),
				genai.NewContentFromText("this should not be processed", "model"),
			},
			maxIterations: 3,
			want: []*genai.Content{
				genai.NewContentFromFunctionCall("exit_loop", map[string]any{}, "model"),
				genai.NewContentFromFunctionResponse("exit_loop", map[string]any{"result": nil}, "user"),
			},
		},
	}

	// Iterate over the test cases
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			// 1. Setup
			mockModel := &testutil.MockModel{Responses: tc.mockResponses}
			exitLoopTool, err := exitlooptool.New()
			if err != nil {
				t.Fatalf("failed to create exit tool: %v", err)
			}

			a, err := llmagent.New(llmagent.Config{
				Name:  "simple agent",
				Model: mockModel,
				Tools: []tool.Tool{exitLoopTool},
			})
			if err != nil {
				t.Fatalf("failed to create llm agent: %v", err)
			}

			looper, err := loopagent.New(loopagent.Config{
				AgentConfig: agent.Config{
					Name:      "looper",
					SubAgents: []agent.Agent{a},
				},
				MaxIterations: tc.maxIterations,
			})
			if err != nil {
				t.Fatalf("failed to create loop agent: %v", err)
			}
			runner := testutil.NewTestAgentRunner(t, looper)

			// 2. Execution and Assertion
			eventCount := 0
			ev := runner.Run(t, "id", "message")

			for got, err := range ev {
				if err != nil {
					// Check if an error was expected
					t.Fatalf("runner returned unexpected error: %v", err)
					// If error was expected, we can stop here or check for a specific error type.
					return
				}

				if eventCount >= len(tc.want) {
					t.Fatalf("stream generated more values than the expected %d. Got: %+v", len(tc.want), got.Content)
				}

				if diff := cmp.Diff(tc.want[eventCount], got.Content, cmpopts.IgnoreFields(genai.FunctionCall{}, "ID"),
					cmpopts.IgnoreFields(genai.FunctionResponse{}, "ID")); diff != "" {
					t.Errorf("LoopAgent Run() mismatch (-want +got):\n%s", diff)
				}
				eventCount++
			}

			// Final check on the number of events
			if eventCount != len(tc.want) {
				t.Errorf("unexpected stream length, want %d got %d", len(tc.want), eventCount)
			}
		})
	}
}

// Fails when exitLoop stops setting Actions().Escalate or
// Actions().SkipSummarization: the loop agent reads Escalate to stop, and the
// flow reads SkipSummarization to end the agent's turn on the response.
func TestExitLoopTool_ResponseEventActions(t *testing.T) {
	type actions struct {
		Escalate          bool
		SkipSummarization bool
	}
	// The text replies are there so that a tool that drops an action keeps the
	// run going until the assertion instead of exhausting the model.
	mockModel := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("exit_loop", map[string]any{}, "model"),
		genai.NewContentFromText("not reached", "model"),
		genai.NewContentFromText("not reached", "model"),
		genai.NewContentFromText("not reached", "model"),
		genai.NewContentFromText("not reached", "model"),
	}}
	exitLoopTool, err := exitlooptool.New()
	if err != nil {
		t.Fatalf("exitlooptool.New() error = %v", err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name:  "worker",
		Model: mockModel,
		Tools: []tool.Tool{exitLoopTool},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	looper, err := loopagent.New(loopagent.Config{
		AgentConfig:   agent.Config{Name: "looper", SubAgents: []agent.Agent{a}},
		MaxIterations: 3,
	})
	if err != nil {
		t.Fatalf("loopagent.New() error = %v", err)
	}
	runner := testutil.NewTestAgentRunner(t, looper)

	var got []actions
	for ev, err := range runner.Run(t, "id", "message") {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if ev.Content == nil || len(ev.Content.Parts) == 0 || ev.Content.Parts[0].FunctionResponse == nil {
			continue
		}
		got = append(got, actions{Escalate: ev.Actions.Escalate, SkipSummarization: ev.Actions.SkipSummarization})
	}

	want := []actions{{Escalate: true, SkipSummarization: true}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("actions of the function-response events mismatch (-want +got):\n%s", diff)
	}
}

// exit_loop returns no result of its own, so after-tool callbacks see nil. The
// model is still sent {"result": null}.
func TestExitLoopToolAfterToolCallbackSeesNoResult(t *testing.T) {
	exitLoopTool, err := exitlooptool.New()
	if err != nil {
		t.Fatalf("failed to create exit tool: %v", err)
	}
	var calls int
	var gotResult map[string]any
	a, err := llmagent.New(llmagent.Config{
		Name: "simple agent",
		Model: &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromFunctionCall("exit_loop", map[string]any{}, "model"),
		}},
		Tools: []tool.Tool{exitLoopTool},
		AfterToolCallbacks: []llmagent.AfterToolCallback{
			func(_ agent.Context, _ tool.Tool, _, result map[string]any, _ error) (map[string]any, error) {
				calls++
				gotResult = result
				return nil, nil
			},
		},
	})
	if err != nil {
		t.Fatalf("failed to create llm agent: %v", err)
	}

	runner := testutil.NewTestAgentRunner(t, a)
	for _, err := range runner.Run(t, "id", "message") {
		if err != nil {
			t.Fatalf("runner returned unexpected error: %v", err)
		}
	}

	if calls != 1 {
		t.Fatalf("after-tool callback ran %d times, want 1", calls)
	}
	if gotResult != nil {
		t.Errorf("after-tool callback result = %v, want nil", gotResult)
	}
}

// A map an after-tool callback returns in place of exit_loop's nil result is
// sent to the model as it is, not wrapped as {"result": ...}.
func TestExitLoopToolAfterToolCallbackReplacesResult(t *testing.T) {
	exitLoopTool, err := exitlooptool.New()
	if err != nil {
		t.Fatalf("failed to create exit tool: %v", err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name: "simple agent",
		Model: &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromFunctionCall("exit_loop", map[string]any{}, "model"),
		}},
		Tools: []tool.Tool{exitLoopTool},
		AfterToolCallbacks: []llmagent.AfterToolCallback{
			func(agent.Context, tool.Tool, map[string]any, map[string]any, error) (map[string]any, error) {
				return map[string]any{"exited": true}, nil
			},
		},
	})
	if err != nil {
		t.Fatalf("failed to create llm agent: %v", err)
	}

	runner := testutil.NewTestAgentRunner(t, a)
	var responses []map[string]any
	for ev, err := range runner.Run(t, "id", "message") {
		if err != nil {
			t.Fatalf("runner returned unexpected error: %v", err)
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil {
				responses = append(responses, p.FunctionResponse.Response)
			}
		}
	}

	want := []map[string]any{{"exited": true}}
	if diff := cmp.Diff(want, responses); diff != "" {
		t.Errorf("function responses mismatch (-want +got):\n%s", diff)
	}
}

// The flow answers an exit_loop call with {"result": null}, so the response
// schema the tool declares to the model must accept that answer.
// Fails when exitLoop's result type declares string-valued responses.
func TestExitLoopToolDeclaredResponseAcceptsNullResult(t *testing.T) {
	exitLoopTool, err := exitlooptool.New()
	if err != nil {
		t.Fatalf("exitlooptool.New() error = %v", err)
	}
	decl := exitLoopTool.(toolinternal.FunctionTool).Declaration()
	schema, ok := decl.ResponseJsonSchema.(*jsonschema.Schema)
	if !ok {
		t.Fatalf("ResponseJsonSchema is %T, want *jsonschema.Schema", decl.ResponseJsonSchema)
	}
	resolved, err := schema.Resolve(nil)
	if err != nil {
		t.Fatalf("Resolve() error = %v", err)
	}

	if err := resolved.Validate(map[string]any{"result": nil}); err != nil {
		t.Errorf("declared response schema rejects {\"result\": null}: %v", err)
	}
}
