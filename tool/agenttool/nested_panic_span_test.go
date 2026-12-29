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

package agenttool_test

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/workflow"
)

// A tool that panics two agents down is recorded where it happened, by the
// workflow node that ran it, and the error that carries it up is wrapped. The
// parent's flow records the panics its own tools recover, so it must not
// record this one again: the second report would name the inner tool on the
// span of the outer one, and the error reaching the parent has already been
// redacted, so it would carry neither the panic value nor the stack.
//
// Everywhere else the flow sees a panic error that is not wrapped, so without
// this the difference between the two is not exercised.
//
// The agent tool's own execute_tool span also carries the failure, recorded by
// the flow that ran it from the redacted error. That one is upstream's and is
// expected; what matters is that it stays redacted and that exactly one report
// carries the value and the stack.
func TestAgentTool_NestedToolPanicIsRecordedOnlyWhereItHappened(t *testing.T) {
	const panicValue = "secret-user-data-123"

	spans := tracetest.NewInMemoryExporter()
	telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(spans)))
	t.Cleanup(telemetry.ApplyEnv)
	t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY")
	telemetry.ApplyEnv()

	inner, err := functiontool.New(functiontool.Config{Name: "inner"}, func(agent.Context, map[string]any) (map[string]any, error) {
		panic(panicValue)
	})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	node, err := workflow.NewToolNode(inner, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("workflow.NewToolNode() error = %v", err)
	}
	// The sub-agent is reached with the request text, which the tool node
	// cannot take as its arguments.
	conv := workflow.NewFunctionNode("conv", func(_ agent.Context, in any) (map[string]any, error) {
		return map[string]any{"in": fmt.Sprint(in)}, nil
	}, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{
		Name:        "wf",
		Description: "Runs the inner tool.",
		Edges:       workflow.Chain(workflow.Start, conv, node),
	})
	if err != nil {
		t.Fatalf("workflowagent.New() error = %v", err)
	}
	m := &testutil.MockModel{Responses: []*genai.Content{
		{Role: "model", Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "wf", Args: map[string]any{"request": "go"}}}}},
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	root, err := llmagent.New(llmagent.Config{Name: "root", Model: m, Tools: []tool.Tool{agenttool.New(wf, nil)}})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	for _, err := range testutil.NewTestAgentRunner(t, root).Run(t, "s1", "hi") {
		if err != nil {
			t.Fatalf("the run failed: %v", err)
		}
	}

	// Each entry is the span an exception naming the inner tool landed on.
	var onSpans []string
	var carryingTheStack int
	for _, span := range spans.GetSpans() {
		for _, event := range span.Events {
			for _, attr := range event.Attributes {
				if attr.Key != "exception.message" {
					continue
				}
				text := attr.Value.AsString()
				if !strings.HasPrefix(text, `panic in tool "inner"`) {
					continue
				}
				onSpans = append(onSpans, span.Name)
				if strings.Contains(text, panicValue) {
					carryingTheStack++
				}
			}
		}
	}
	// The workflow's node_panic span is where the panic is reported in full.
	// The agent tool's execute_tool span carries the redacted message, and
	// nothing else records it: a third entry would be the parent's flow
	// reporting a panic it did not see.
	want := []string{"execute_tool wf", "node_panic"}
	slices.Sort(onSpans)
	if !slices.Equal(onSpans, want) {
		t.Errorf("the inner tool's panic was recorded on %q, want exactly %q", onSpans, want)
	}
	if carryingTheStack != 1 {
		t.Errorf("%d of the recorded errors carry the panic value and the stack, want 1: only node_panic may", carryingTheStack)
	}
}
