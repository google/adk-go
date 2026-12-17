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

package telemetry

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"

	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/telemetry/metrics"
	"google.golang.org/adk/v2/internal/telemetry/toolscope"
)

func TestWithErrorType_CanceledIgnored(t *testing.T) {
	err := metrics.WithErrorType(fmt.Errorf("canceled: %w", context.Canceled), "SKILL_NOT_FOUND")
	if got := notCanceledError(err); got != nil {
		t.Fatalf("notCanceledError(%v) = %v, want nil", err, got)
	}
}

func TestSkillTelemetry_Spans(t *testing.T) {
	t.Run("confirmed load_skill sets refined span name and attributes", func(t *testing.T) {
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		exporter := setupTestTracer(t)

		toolCtx, toolSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName:  "load_skill",
			AgentName: "specialist",
		})
		scope := toolscope.FromContext(toolCtx)
		scope.TrackSkillLoad("weather-report")
		scope.ConfirmSkillLoad("weather-report", "Formats weather reports.")
		toolSpan.End()
		toolSpan.End() // idempotent double End

		spans := exporter.GetSpans()
		if len(spans) != 1 {
			t.Fatalf("got %d spans, want 1", len(spans))
		}
		if spans[0].Name != "execute_tool load_skill weather-report" {
			t.Errorf("span name = %q, want 'execute_tool load_skill weather-report'", spans[0].Name)
		}
		attrs := attributesToMap(spans[0].Attributes)
		if got, want := attrs[genAISkillName], "weather-report"; got != want {
			t.Errorf("gen_ai.skill.name = %q, want %q", got, want)
		}
		if got, want := attrs[genAISkillDescription], "Formats weather reports."; got != want {
			t.Errorf("gen_ai.skill.description = %q, want %q", got, want)
		}
	})

	t.Run("unconfirmed failed load_skill sets raw span name and semantic error.type on span and duration metric", func(t *testing.T) {
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		exporter := setupTestTracer(t)
		reader := setupTestMeter(t)

		toolCtx, toolSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName:  "load_skill",
			AgentName: "specialist",
		})
		toolscope.FromContext(toolCtx).TrackSkillLoad("nonexistent-skill")
		toolSpan.RecordError(metrics.WithErrorType(errors.New("not found"), "SKILL_NOT_FOUND"))
		toolSpan.End()

		spans := exporter.GetSpans()
		if len(spans) != 1 || spans[0].Name != "execute_tool load_skill nonexistent-skill" {
			t.Fatalf("unexpected spans: %v", spans)
		}
		attrs := attributesToMap(spans[0].Attributes)
		if attrs[genAISkillName] != "nonexistent-skill" {
			t.Errorf("span gen_ai.skill.name = %q, want nonexistent-skill", attrs[genAISkillName])
		}
		if _, hasDesc := attrs[genAISkillDescription]; hasDesc {
			t.Errorf("unconfirmed skill should omit gen_ai.skill.description")
		}
		if attrs[semconv.ErrorTypeKey] != "SKILL_NOT_FOUND" {
			t.Errorf("span error.type = %q, want SKILL_NOT_FOUND", attrs[semconv.ErrorTypeKey])
		}

		got := collectMetrics(t, reader)
		pts := got["gen_ai.execute_tool.duration"]
		if len(pts) != 1 {
			t.Fatalf("got %d execute_tool.duration points, want 1", len(pts))
		}
		if pts[0].Attrs[semconv.ErrorTypeKey] != "SKILL_NOT_FOUND" {
			t.Errorf("duration metric error.type = %q, want SKILL_NOT_FOUND", pts[0].Attrs[semconv.ErrorTypeKey])
		}
	})

	t.Run("load_skill_resource sets refined name and attributes", func(t *testing.T) {
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		exporter := setupTestTracer(t)

		toolCtx, toolSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName:  "load_skill_resource",
			AgentName: "specialist",
		})
		toolscope.FromContext(toolCtx).TrackSkillResourceLoad("weather-report", "references/units.md")
		toolSpan.End()

		spans := exporter.GetSpans()
		if len(spans) != 1 || spans[0].Name != "execute_tool load_skill_resource weather-report references/units.md" {
			t.Fatalf("unexpected spans: %v", spans)
		}
		attrs := attributesToMap(spans[0].Attributes)
		if attrs[genAISkillName] != "weather-report" ||
			attrs[genAISkillResourceName] != "references/units.md" {
			t.Errorf("unexpected resource span attrs: %v", attrs)
		}
	})

	t.Run("legacy schema keeps unrefined span name while recording skill attributes", func(t *testing.T) {
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_36")
		exporter := setupTestTracer(t)

		toolCtx, toolSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName:  "load_skill",
			AgentName: "specialist",
		})
		scope := toolscope.FromContext(toolCtx)
		scope.TrackSkillLoad("weather-report")
		scope.ConfirmSkillLoad("weather-report", "Formats weather reports.")
		toolSpan.End()

		resCtx, resSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
			ToolName:  "load_skill_resource",
			AgentName: "specialist",
		})
		toolscope.FromContext(resCtx).TrackSkillResourceLoad("weather-report", "references/units.md")
		resSpan.End()

		spans := exporter.GetSpans()
		if len(spans) != 2 {
			t.Fatalf("got %d spans, want 2", len(spans))
		}
		if spans[0].Name != "execute_tool load_skill" {
			t.Errorf("legacy load_skill span name = %q, want 'execute_tool load_skill'", spans[0].Name)
		}
		if attributesToMap(spans[0].Attributes)[genAISkillName] != "weather-report" {
			t.Errorf("legacy load_skill missing gen_ai.skill.name")
		}
		if spans[1].Name != "execute_tool load_skill_resource" {
			t.Errorf("legacy load_skill_resource span name = %q, want 'execute_tool load_skill_resource'", spans[1].Name)
		}
		if attributesToMap(spans[1].Attributes)[genAISkillResourceName] != "references/units.md" {
			t.Errorf("legacy load_skill_resource missing gen_ai.skill.resource.name")
		}
	})
}

func TestSkillTelemetry_ScopeIsolation(t *testing.T) {
	if got := toolscope.FromContext(t.Context()); got != nil {
		t.Fatalf("toolscope.FromContext(plain) = %v, want nil", got)
	}

	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	exporter := setupTestTracer(t)
	ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
	a := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "sub"}

	wfCtx, wfSpan := StartInvocationSpan(t.Context(), a, "s1")
	toolCtx, toolSpan := StartExecuteToolSpan(wfCtx, StartExecuteToolSpanParams{
		ToolName:  "outer_tool",
		AgentName: "root",
	})

	agentCtx, agentSpan := startAgentSpan(toolCtx, ictx, a)
	if got := toolscope.FromContext(agentCtx); got != nil {
		t.Errorf("nested invoke_agent should clear outer tool scope, got %v", got)
	}
	agentSpan.End()

	wfAgent := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "nested_wf"}
	nestedWfCtx, nestedWfSpan := startAgentSpan(toolCtx, ictx, wfAgent)
	if got := toolscope.FromContext(nestedWfCtx); got != nil {
		t.Errorf("nested invoke_workflow should clear outer tool scope, got %v", got)
	}
	nestedWfSpan.End()

	invCtx, invSpan := StartInvocationSpan(toolCtx, a, "s1")
	if got := toolscope.FromContext(invCtx); got != nil {
		t.Errorf("nested StartInvocationSpan (inside workflow) should clear outer tool scope, got %v", got)
	}
	invSpan.End()

	nodeCtx, nodeSpan := StartNodeSpan(toolCtx, ictx, OperationNode{Node: fakeWorkflowNode("n1")})
	if got := toolscope.FromContext(nodeCtx); got != nil {
		t.Errorf("nested invoke_node should clear outer tool scope, got %v", got)
	}
	nodeSpan.End()

	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_36")
	legacyInvCtx, legacyInvSpan := StartInvocationSpan(toolCtx, a, "s1")
	if got := toolscope.FromContext(legacyInvCtx); got != nil {
		t.Errorf("legacy StartInvocationSpan should clear outer tool scope, got %v", got)
	}
	legacyInvSpan.End()

	toolSpan.End()
	wfSpan.End()

	for _, sp := range exporter.GetSpans() {
		if sp.Name != "execute_tool outer_tool" && strings.HasPrefix(sp.Name, "execute_tool ") {
			t.Errorf("outer tool span was polluted: %q", sp.Name)
		}
	}
}

type fakeWorkflowNode string

func (n fakeWorkflowNode) Name() string { return string(n) }

func TestSkillTelemetry_CanonicalNameUpdates(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	exporter := setupTestTracer(t)

	ctx1, span1 := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{ToolName: "load_skill", AgentName: "a"})
	s1 := toolscope.FromContext(ctx1)
	s1.TrackSkillLoad("initial")
	s1.ConfirmSkillLoad("", "desc1")
	span1.End()

	ctx2, span2 := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{ToolName: "load_skill", AgentName: "a"})
	s2 := toolscope.FromContext(ctx2)
	s2.TrackSkillLoad("alias")
	s2.ConfirmSkillLoad("canonical", "desc2")
	span2.End()

	wantNames := []string{
		"execute_tool load_skill initial",
		"execute_tool load_skill canonical",
	}
	spans := exporter.GetSpans()
	if len(spans) != len(wantNames) {
		t.Fatalf("got %d spans, want %d", len(spans), len(wantNames))
	}
	for i, want := range wantNames {
		if spans[i].Name != want {
			t.Errorf("span[%d].Name = %q, want %q", i, spans[i].Name, want)
		}
	}
}

func TestSkillTelemetry_ConcurrentExecuteToolSpans(t *testing.T) {
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	exporter := setupTestTracer(t)

	const n = 20
	var wg sync.WaitGroup
	for range n {
		wg.Go(func() {
			tCtx, tSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{
				ToolName:  "load_skill",
				AgentName: "specialist",
			})
			scope := toolscope.FromContext(tCtx)
			scope.TrackSkillLoad("weather-report")
			scope.ConfirmSkillLoad("weather-report", "desc")
			tSpan.End()
		})
	}
	wg.Wait()

	var matched int
	for _, sp := range exporter.GetSpans() {
		if sp.Name == "execute_tool load_skill weather-report" {
			matched++
		}
	}
	if matched != n {
		t.Errorf("matched %d refined skill spans, want %d", matched, n)
	}
}
