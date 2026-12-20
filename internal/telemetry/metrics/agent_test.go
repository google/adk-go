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
