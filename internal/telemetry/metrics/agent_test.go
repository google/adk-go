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

	"google.golang.org/adk/v2/internal/telemetry/tokenusage"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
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
	RecordInvokeWorkflowDuration(ctx, InvokeWorkflowParams{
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

const (
	experimentalTelemetryEnvVar         = "ADK_EXPERIMENTAL_TELEMETRY"
	experimentalTelemetryFeaturesEnvVar = "ADK_EXPERIMENTAL_TELEMETRY_FEATURES"
)

func TestAgentScopeTokenGating(t *testing.T) {
	t.Run("disabled token_usage skips token accumulation on hot path", func(t *testing.T) {
		t.Setenv(experimentalTelemetryEnvVar, "")
		t.Setenv(experimentalTelemetryFeaturesEnvVar, "")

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
		t.Setenv(experimentalTelemetryEnvVar, "")
		t.Setenv(experimentalTelemetryFeaturesEnvVar, "")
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
		t.Setenv(experimentalTelemetryEnvVar, "true")
		t.Setenv(experimentalTelemetryFeaturesEnvVar, "")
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
		t.Setenv(experimentalTelemetryEnvVar, "")
		t.Setenv(experimentalTelemetryFeaturesEnvVar, "token_usage")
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
