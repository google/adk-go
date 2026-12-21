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

package metrics

import (
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/attribute"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/telemetry/telemetryenv"
	"google.golang.org/adk/v2/internal/telemetry/tokenusage"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
	"google.golang.org/adk/v2/internal/telemetry/workflowscope"
)

func TestAgentScope(t *testing.T) {
	ctx, scope := WithAgentScope(t.Context())
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			CountInferenceCall(ctx)
			CountToolCall(ctx)
		})
	}
	wg.Wait()

	cleared := ClearAgentScope(ctx)
	CountInferenceCall(cleared)
	CountToolCall(cleared)

	reader := setupTestMeter(t)
	RecordInvokeAgent(ctx, InvokeAgentParams{
		AgentName:       "worker",
		EmitsCallCounts: true,
		Scope:           scope,
		Duration:        250 * time.Millisecond,
	})

	got := collectMetrics(t, reader)
	if pts := got["gen_ai.invoke_agent.inference_calls"]; len(pts) != 1 || pts[0].Value != 4 {
		t.Errorf("invoke_agent.inference_calls = %+v, want 4", pts)
	}
	if pts := got["gen_ai.invoke_agent.tool_calls"]; len(pts) != 1 || pts[0].Value != 4 {
		t.Errorf("invoke_agent.tool_calls = %+v, want 4", pts)
	}
}

func TestRecordAgentToolAndWorkflowMetrics(t *testing.T) {
	reader := setupTestMeter(t)
	ctx := t.Context()

	RecordExecuteToolDuration(ctx, ExecuteToolParams{
		ToolName:  "lookup",
		ToolType:  tooltype.Function,
		AgentName: "worker",
		Duration:  50 * time.Millisecond,
		Err:       genai.APIError{Code: 503},
	})
	RecordInvokeWorkflow(ctx, InvokeWorkflowParams{
		WorkflowName: "pipeline",
		Nested:       true,
		Duration:     2 * time.Second,
	})

	got := collectMetrics(t, reader)
	wantTool := map[attribute.Key]string{
		semconv.GenAIToolNameKey:  "lookup",
		semconv.GenAIToolTypeKey:  "function",
		semconv.GenAIAgentNameKey: "worker",
		semconv.ErrorTypeKey:      "503",
	}
	if pts := got["gen_ai.execute_tool.duration"]; len(pts) != 1 || pts[0].Value != 0.05 {
		t.Fatalf("execute_tool.duration = %+v, want single point with value 0.05", pts)
	} else if diff := cmp.Diff(wantTool, pts[0].Attrs); diff != "" {
		t.Errorf("execute_tool.duration attrs mismatch (-want +got):\n%s", diff)
	}

	wantWorkflow := map[attribute.Key]string{
		semconv.GenAIOperationNameKey: "invoke_workflow",
		genAIWorkflowName:             "pipeline",
		genAIWorkflowNested:           "true",
	}
	if pts := got["gen_ai.invoke_workflow.duration"]; len(pts) != 1 || pts[0].Value != 2 {
		t.Fatalf("invoke_workflow.duration = %+v, want single point with value 2", pts)
	} else if diff := cmp.Diff(wantWorkflow, pts[0].Attrs); diff != "" {
		t.Errorf("invoke_workflow.duration attrs mismatch (-want +got):\n%s", diff)
	}
}

func TestAgentScopeTokenGating(t *testing.T) {
	t.Run("disabled token_usage skips token accumulation on hot path", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "")

		aCtx, as := WithAgentScope(t.Context())
		CountInferenceCall(aCtx)
		CountToolCall(aCtx)
		accumulateTokens(aCtx, tokenusage.Usage{Input: 100, Output: 25})

		if as.inferenceCalls.Load() != 1 || as.toolCalls.Load() != 1 {
			t.Errorf("agent call counts = (%d, %d), want (1, 1)", as.inferenceCalls.Load(), as.toolCalls.Load())
		}
		if _, reported := as.tokens.Snapshot(); reported {
			t.Error("agent tokens accumulated despite token_usage disabled")
		}
	})

	t.Run("disabled token_usage omits tokens at flush even if populated", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "")
		reader := setupTestMeter(t)

		aCtx, as := WithAgentScope(t.Context())
		as.tokens.Add(tokenusage.Usage{Input: 10, Output: 5})
		RecordInvokeAgent(aCtx, InvokeAgentParams{AgentName: "worker", EmitsCallCounts: true, Scope: as, Duration: time.Second})

		got := collectMetrics(t, reader)
		if pts := got["adk.experimental.invoke_agent.total_tokens"]; len(pts) != 0 {
			t.Errorf("invoke_agent.total_tokens = %+v, want none when token_usage disabled", pts)
		}
	})

	t.Run("nil scope records duration without panicking or emitting token histograms", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "")
		reader := setupTestMeter(t)

		RecordInvokeAgent(t.Context(), InvokeAgentParams{AgentName: "worker", EmitsCallCounts: true, Duration: time.Second})

		got := collectMetrics(t, reader)
		if pts := got["gen_ai.invoke_agent.duration"]; len(pts) != 1 {
			t.Errorf("invoke_agent.duration = %+v, want 1 point", pts)
		}
		if pts := got["adk.experimental.invoke_agent.total_tokens"]; len(pts) != 0 {
			t.Errorf("invoke_agent.total_tokens = %+v, want none for nil scope", pts)
		}
	})

	t.Run("enabled token_usage ignores unreported usage and handles output-only and concurrent adds", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "token_usage")
		reader := setupTestMeter(t)

		// Concurrent adds, unreported usage guard, and ClearAgentScope isolation.
		aCtx, as := WithAgentScope(t.Context())
		var wg sync.WaitGroup
		for range 4 {
			wg.Go(func() {
				accumulateTokens(aCtx, tokenusage.Usage{Input: 10, Output: 3, CacheRead: 2, Reasoning: 1, ToolInput: 1})
				accumulateTokens(aCtx, tokenusage.Usage{CacheRead: 99, ToolInput: 99}) // unreported: must be ignored
			})
		}
		wg.Wait()
		accumulateTokens(ClearAgentScope(aCtx), tokenusage.Usage{Input: 500, Output: 500})
		RecordInvokeAgent(aCtx, InvokeAgentParams{AgentName: "worker", EmitsCallCounts: true, Scope: as, Duration: time.Second})

		// Output-only usage (input == 0, output > 0) still counts as reported.
		outCtx, outScope := WithAgentScope(t.Context())
		accumulateTokens(outCtx, tokenusage.Usage{Output: 15, Reasoning: 4})
		RecordInvokeAgent(outCtx, InvokeAgentParams{AgentName: "output_only", EmitsCallCounts: true, Scope: outScope, Duration: time.Second})

		got := collectMetrics(t, reader)
		findAgent := func(metricName, agentName string) metricPoint {
			t.Helper()
			for _, p := range got[metricName] {
				if p.Attrs[semconv.GenAIAgentNameKey] == agentName {
					return p
				}
			}
			t.Fatalf("%s: missing point for %q in %+v", metricName, agentName, got[metricName])
			return metricPoint{}
		}

		if p := findAgent("adk.experimental.invoke_agent.total_tokens", "worker"); p.Value != 52 {
			t.Errorf("worker total_tokens = %v, want 52", p.Value)
		}
		if p := findAgent("adk.experimental.invoke_agent.cache_read.input_tokens", "worker"); p.Value != 8 {
			t.Errorf("worker cache_read.input_tokens = %v, want 8 (unreported CacheRead=99 must be ignored)", p.Value)
		}
		if p := findAgent("adk.experimental.invoke_agent.tool.input_tokens", "worker"); p.Value != 4 {
			t.Errorf("worker tool.input_tokens = %v, want 4 (unreported ToolInput=99 must be ignored)", p.Value)
		}
		if p := findAgent("adk.experimental.invoke_agent.input_tokens", "output_only"); p.Value != 0 {
			t.Errorf("output_only input_tokens = %v, want 0", p.Value)
		}
		if p := findAgent("adk.experimental.invoke_agent.output_tokens", "output_only"); p.Value != 15 {
			t.Errorf("output_only output_tokens = %v, want 15", p.Value)
		}
		if p := findAgent("adk.experimental.invoke_agent.total_tokens", "output_only"); p.Value != 15 {
			t.Errorf("output_only total_tokens = %v, want 15", p.Value)
		}
	})
}

func TestWorkflowScopeAndHotPathGating(t *testing.T) {
	t.Run("disabled features skip workflow accumulation on hot path", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "")

		ws := workflowscope.New(nil, "root")
		wfCtx := workflowscope.NewContext(t.Context(), ws)
		aCtx, as := WithAgentScope(wfCtx)

		CountInferenceCall(aCtx)
		CountToolCall(aCtx)
		ws.AddCompaction()
		accumulateTokens(aCtx, tokenusage.Usage{Input: 100, Output: 25})

		if as.inferenceCalls.Load() != 1 || as.toolCalls.Load() != 1 {
			t.Errorf("agent call counts = (%d, %d), want (1, 1)", as.inferenceCalls.Load(), as.toolCalls.Load())
		}
		if ws.InferenceCalls() != 0 || ws.ToolCalls() != 0 || ws.Compactions() != 0 {
			t.Errorf("workflow counts = (%d, %d, %d), want (0, 0, 0) when workflow disabled",
				ws.InferenceCalls(), ws.ToolCalls(), ws.Compactions())
		}
		if _, reported := ws.Tokens(); reported {
			t.Error("workflow tokens accumulated despite workflow/token_usage disabled")
		}
	})

	t.Run("token_usage only skips workflow counts and tokens on hot path", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "token_usage")

		ws := workflowscope.New(nil, "root")
		wfCtx := workflowscope.NewContext(t.Context(), ws)
		aCtx, as := WithAgentScope(wfCtx)

		CountInferenceCall(aCtx)
		CountToolCall(aCtx)
		accumulateTokens(aCtx, tokenusage.Usage{Input: 40, Output: 10})

		if _, reported := as.tokens.Snapshot(); !reported {
			t.Error("agent tokens not accumulated despite token_usage enabled")
		}
		if ws.InferenceCalls() != 0 || ws.ToolCalls() != 0 {
			t.Errorf("workflow counts = (%d, %d), want (0, 0) when only token_usage enabled",
				ws.InferenceCalls(), ws.ToolCalls())
		}
		if _, reported := ws.Tokens(); reported {
			t.Error("workflow tokens accumulated despite workflow disabled")
		}
	})

	t.Run("workflow only accumulates counts but omits tokens on flush", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "workflow")
		reader := setupTestMeter(t)

		ws := workflowscope.New(nil, "root")
		wfCtx := workflowscope.NewContext(t.Context(), ws)
		aCtx, as := WithAgentScope(wfCtx)

		CountInferenceCall(aCtx)
		CountToolCall(aCtx)
		accumulateTokens(aCtx, tokenusage.Usage{Input: 40, Output: 10})

		if ws.InferenceCalls() != 1 || ws.ToolCalls() != 1 {
			t.Errorf("workflow counts = (%d, %d), want (1, 1) when workflow enabled",
				ws.InferenceCalls(), ws.ToolCalls())
		}
		if _, reported := as.tokens.Snapshot(); reported {
			t.Error("agent tokens accumulated despite token_usage disabled")
		}
		if _, reported := ws.Tokens(); reported {
			t.Error("workflow tokens accumulated despite token_usage disabled")
		}

		RecordInvokeWorkflow(wfCtx, InvokeWorkflowParams{WorkflowName: "root", Scope: ws, Duration: time.Second})

		got := collectMetrics(t, reader)
		if pts := got["adk.experimental.invoke_workflow.inference_calls"]; len(pts) != 1 || pts[0].Value != 1 {
			t.Errorf("invoke_workflow.inference_calls = %+v, want 1", pts)
		}
		if pts := got["adk.experimental.invoke_workflow.tool_calls"]; len(pts) != 1 || pts[0].Value != 1 {
			t.Errorf("invoke_workflow.tool_calls = %+v, want 1", pts)
		}
		if pts := got["adk.experimental.invoke_workflow.total_tokens"]; len(pts) != 0 {
			t.Errorf("invoke_workflow.total_tokens = %+v, want none when token_usage disabled", pts)
		}
	})

	t.Run("enabled features roll up across nested workflow scopes", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		reader := setupTestMeter(t)

		outer := workflowscope.New(nil, "outer")
		outerCtx := workflowscope.NewContext(t.Context(), outer)
		inner := workflowscope.New(outer, "inner")
		innerCtx := workflowscope.NewContext(outerCtx, inner)
		agentCtx, agent := WithAgentScope(innerCtx)

		CountInferenceCall(agentCtx)
		CountToolCall(agentCtx)
		inner.AddCompaction()
		accumulateTokens(agentCtx, tokenusage.Usage{Input: 40, Output: 10, CacheRead: 5, Reasoning: 2, ToolInput: 3})

		RecordInvokeAgent(agentCtx, InvokeAgentParams{AgentName: "worker", EmitsCallCounts: true, Scope: agent, Duration: time.Second})
		RecordInvokeWorkflow(innerCtx, InvokeWorkflowParams{WorkflowName: "inner", Nested: false, EmitCompactions: true, Scope: inner, Duration: time.Second})
		RecordInvokeWorkflow(outerCtx, InvokeWorkflowParams{WorkflowName: "outer", Nested: false, EmitCompactions: false, Scope: outer, Duration: 2 * time.Second})

		got := collectMetrics(t, reader)
		if pts := got["adk.experimental.invoke_agent.total_tokens"]; len(pts) != 1 || pts[0].Value != 50 {
			t.Errorf("invoke_agent.total_tokens = %+v, want 50", pts)
		}
		if pts := got["adk.experimental.invoke_workflow.compactions"]; len(pts) != 1 || pts[0].Attrs[genAIWorkflowName] != "inner" || pts[0].Value != 1 {
			t.Fatalf("invoke_workflow.compactions = %+v, want single inner point=1 (outer omitted with EmitCompactions=false)", pts)
		}
		// Duration omits nested when Nested=false, while experimental metrics still mark nested via Scope.Nested().
		for _, p := range got["gen_ai.invoke_workflow.duration"] {
			if p.Attrs[genAIWorkflowNested] != "" {
				t.Errorf("invoke_workflow.duration unexpectedly set nested on %+v", p)
			}
		}
		var sawInnerNested bool
		for _, p := range got["adk.experimental.invoke_workflow.total_tokens"] {
			if p.Attrs[genAIWorkflowName] == "inner" && p.Attrs[adkExperimentalRootAgentName] == "outer" && p.Attrs[genAIWorkflowNested] == "true" && p.Value == 50 {
				sawInnerNested = true
			}
		}
		if !sawInnerNested {
			t.Errorf("missing nested inner workflow token point with root_agent=outer: %+v", got["adk.experimental.invoke_workflow.total_tokens"])
		}
	})
}
