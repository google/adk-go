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
	"iter"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"google.golang.org/genai"

	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/telemetry/errortype"
	"google.golang.org/adk/v2/internal/telemetry/telemetryenv"
	"google.golang.org/adk/v2/internal/telemetry/toolscope"
	"google.golang.org/adk/v2/model"
)

var adkExperimentalRootAgentName = attribute.Key("adk.experimental.root_agent.name")

func runMockInference(ctx context.Context, usage *genai.GenerateContentResponseUsageMetadata, callErr error) {
	params := GenerateContentParams{
		ModelName: "mock-model",
		Provider:  "gcp.gemini",
		Request:   &model.LLMRequest{Model: "mock-model"},
	}
	call := func(context.Context) iter.Seq2[*model.LLMResponse, error] {
		return func(yield func(*model.LLMResponse, error) bool) {
			if usage != nil {
				if !yield(&model.LLMResponse{
					Content:       genai.NewContentFromText("ok", genai.RoleModel),
					FinishReason:  genai.FinishReasonStop,
					UsageMetadata: usage,
				}, nil) {
					return
				}
			}
			if callErr != nil {
				yield(nil, callErr)
			}
		}
	}
	for range InstrumentGenerateContent(ctx, params, func(r *model.LLMResponse) (*model.LLMResponse, string) { return r, "e1" }, call) { //nolint:errcheck // test checks metrics
	}
}

func runMockTool(ctx context.Context, toolName, agentName string) {
	_, span := StartExecuteToolSpan(ctx, StartExecuteToolSpanParams{
		ToolName:  toolName,
		AgentName: agentName,
	})
	span.End()
}

func experimentalMetricNames(got map[string][]metricPoint) []string {
	var names []string
	for name := range got {
		if strings.HasPrefix(name, "adk.experimental.") {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	return names
}

func findPointByAttrs(t *testing.T, points []metricPoint, want map[attribute.Key]string) metricPoint {
	t.Helper()
	for _, p := range points {
		if cmp.Equal(want, p.Attrs) {
			return p
		}
	}
	t.Fatalf("no point matching attrs %v in %+v", want, points)
	return metricPoint{}
}

func TestExperimentalMetrics_FeatureGates(t *testing.T) {
	agentTokenMetrics := []string{
		"adk.experimental.invoke_agent.cache_read.input_tokens",
		"adk.experimental.invoke_agent.input_tokens",
		"adk.experimental.invoke_agent.output_tokens",
		"adk.experimental.invoke_agent.reasoning.output_tokens",
		"adk.experimental.invoke_agent.tool.input_tokens",
		"adk.experimental.invoke_agent.total_tokens",
	}
	workflowTokenMetrics := []string{
		"adk.experimental.invoke_workflow.cache_read.input_tokens",
		"adk.experimental.invoke_workflow.input_tokens",
		"adk.experimental.invoke_workflow.output_tokens",
		"adk.experimental.invoke_workflow.reasoning.output_tokens",
		"adk.experimental.invoke_workflow.tool.input_tokens",
		"adk.experimental.invoke_workflow.total_tokens",
	}
	workflowCallMetrics := []string{
		"adk.experimental.invoke_workflow.inference_calls",
		"adk.experimental.invoke_workflow.tool_calls",
	}
	workflowCompactionMetrics := []string{
		"adk.experimental.invoke_workflow.compactions",
	}
	skillMetrics := []string{
		"adk.experimental.invoke_agent.skill.loads",
		"adk.experimental.skill.loads",
	}
	workflowSkillMetrics := []string{
		"adk.experimental.invoke_workflow.skill.loads",
	}
	workflowAndTokenMetrics := slices.Concat(agentTokenMetrics, workflowTokenMetrics, workflowCallMetrics)
	slices.Sort(workflowAndTokenMetrics)
	workflowAndCompactionMetrics := slices.Concat(workflowCallMetrics, workflowCompactionMetrics)
	slices.Sort(workflowAndCompactionMetrics)
	workflowAndSkillMetrics := slices.Concat(workflowCallMetrics, skillMetrics, workflowSkillMetrics)
	slices.Sort(workflowAndSkillMetrics)
	allExperimental := slices.Concat(agentTokenMetrics, workflowTokenMetrics, workflowCallMetrics, workflowCompactionMetrics, skillMetrics, workflowSkillMetrics)
	slices.Sort(allExperimental)

	tests := []struct {
		name     string
		blanket  string
		features string
		want     []string
	}{
		{name: "off by default"},
		{name: "blanket true enables all 18", blanket: "true", want: allExperimental},
		{name: "blanket 1 enables all 18", blanket: "1", want: allExperimental},
		{name: "token_usage only enables agent tokens", features: "token_usage", want: agentTokenMetrics},
		{name: "workflow only enables workflow call counts", features: "workflow", want: workflowCallMetrics},
		{name: "compaction alone enables nothing", features: "compaction"},
		{name: "skills only enables skill counter and agent skill loads", features: "skills", want: skillMetrics},
		{
			name:     "workflow and token_usage enable agent tokens, workflow tokens, and workflow calls",
			features: "workflow,token_usage",
			want:     workflowAndTokenMetrics,
		},
		{
			name:     "workflow and compaction enable workflow calls and compactions",
			features: "workflow,compaction",
			want:     workflowAndCompactionMetrics,
		},
		{
			name:     "workflow and skills enable skill metrics, workflow calls, and workflow skill loads",
			features: "workflow,skills",
			want:     workflowAndSkillMetrics,
		},
		{
			name:     "blanket false keeps named feature enabled",
			blanket:  "false",
			features: "token_usage",
			want:     agentTokenMetrics,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(telemetryenv.ExperimentalTelemetry, tc.blanket)
			t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, tc.features)
			t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
			setupTestTracer(t)
			reader := setupTestMeter(t)

			ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
			root := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "root"}

			wfCtx, wfSpan := StartInvocationSpan(t.Context(), root, "s1")
			agentCtx, agentSpan := startAgentSpan(wfCtx, ictx, root)
			runMockInference(agentCtx, &genai.GenerateContentResponseUsageMetadata{
				PromptTokenCount:     10,
				CandidatesTokenCount: 5,
			}, nil)
			toolCtx, toolSpan := StartExecuteToolSpan(agentCtx, StartExecuteToolSpanParams{
				ToolName:  "load_skill",
				AgentName: root.Name(),
			})
			sc := toolscope.FromContext(toolCtx)
			sc.TrackSkillLoad("weather-report")
			sc.ConfirmSkillLoad("weather-report", "Formats weather.")
			toolSpan.End()
			CountCompaction(agentCtx)
			agentSpan.End()
			wfSpan.End()

			metrics := collectMetrics(t, reader)
			got := experimentalMetricNames(metrics)
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("experimental metrics mismatch (-want +got):\n%s", diff)
			}
			if slices.Contains(tc.want, "adk.experimental.invoke_workflow.inference_calls") {
				if pts := metrics["adk.experimental.invoke_workflow.inference_calls"]; len(pts) != 1 || pts[0].Value != 1 {
					t.Errorf("invoke_workflow.inference_calls = %+v, want 1", pts)
				}
				if pts := metrics["adk.experimental.invoke_workflow.tool_calls"]; len(pts) != 1 || pts[0].Value != 1 {
					t.Errorf("invoke_workflow.tool_calls = %+v, want 1", pts)
				}
			}
		})
	}
}

func TestExperimentalAgentTokenRollup(t *testing.T) {
	t.Run("sums multiple calls and derives total", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "token_usage")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		a := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "worker"}
		ctx, span := startAgentSpan(t.Context(), ictx, a)

		runMockInference(ctx, &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:        100,
			ToolUsePromptTokenCount: 20,
			CandidatesTokenCount:    30,
			ThoughtsTokenCount:      10,
			CachedContentTokenCount: 40,
			TotalTokenCount:         9999, // ignored; total is derived from input + output
		}, nil)
		runMockInference(ctx, &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:        50,
			ToolUsePromptTokenCount: 5,
			CandidatesTokenCount:    15,
			ThoughtsTokenCount:      3,
			CachedContentTokenCount: 10,
			TotalTokenCount:         8888,
		}, nil)
		span.End()

		got := collectMetrics(t, reader)
		wantAttrs := map[attribute.Key]string{semconv.GenAIAgentNameKey: "worker"}
		wantValues := map[string]float64{
			"adk.experimental.invoke_agent.input_tokens":            175,
			"adk.experimental.invoke_agent.output_tokens":           58,
			"adk.experimental.invoke_agent.total_tokens":            233,
			"adk.experimental.invoke_agent.cache_read.input_tokens": 50,
			"adk.experimental.invoke_agent.reasoning.output_tokens": 13,
			"adk.experimental.invoke_agent.tool.input_tokens":       25,
		}
		for name, wantVal := range wantValues {
			pts := got[name]
			if len(pts) != 1 {
				t.Fatalf("%s: got %d points, want 1", name, len(pts))
			}
			if diff := cmp.Diff(wantAttrs, pts[0].Attrs); diff != "" {
				t.Errorf("%s attrs mismatch (-want +got):\n%s", name, diff)
			}
			if pts[0].Value != wantVal || pts[0].Count != 1 {
				t.Errorf("%s = (sum=%v, count=%d), want (%v, 1)", name, pts[0].Value, pts[0].Count, wantVal)
			}
		}
	})

	t.Run("records genuine zero subset buckets when usage is reported", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		a := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "plain"}
		ctx, span := startAgentSpan(t.Context(), ictx, a)
		runMockInference(ctx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 42}, nil)
		span.End()

		got := collectMetrics(t, reader)
		wantValues := map[string]float64{
			"adk.experimental.invoke_agent.input_tokens":            42,
			"adk.experimental.invoke_agent.output_tokens":           0,
			"adk.experimental.invoke_agent.total_tokens":            42,
			"adk.experimental.invoke_agent.cache_read.input_tokens": 0,
			"adk.experimental.invoke_agent.reasoning.output_tokens": 0,
			"adk.experimental.invoke_agent.tool.input_tokens":       0,
		}
		for name, wantVal := range wantValues {
			pts := got[name]
			if len(pts) != 1 || pts[0].Value != wantVal || pts[0].Count != 1 {
				t.Errorf("%s = %+v, want single point with sum=%v count=1", name, pts, wantVal)
			}
		}
	})

	t.Run("omits token metrics when no usage reported or pure delegator", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		noCall := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "no_call"}
		_, sp1 := startAgentSpan(t.Context(), ictx, noCall)
		sp1.End()

		noUsage := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "no_usage"}
		ctx2, sp2 := startAgentSpan(t.Context(), ictx, noUsage)
		runMockInference(ctx2, &genai.GenerateContentResponseUsageMetadata{TotalTokenCount: 99}, nil)
		runMockInference(ctx2, nil, errors.New("upstream failed"))
		sp2.End()

		seq := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeSequentialAgent}, name: "seq"}
		seqCtx, spSeq := startAgentSpan(t.Context(), ictx, seq)
		child := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "child"}
		childCtx, spChild := startAgentSpan(seqCtx, ictx, child)
		runMockInference(childCtx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 25, CandidatesTokenCount: 5}, nil)
		spChild.End()
		spSeq.End()

		got := collectMetrics(t, reader)
		pts := got["adk.experimental.invoke_agent.input_tokens"]
		if len(pts) != 1 || pts[0].Attrs[semconv.GenAIAgentNameKey] != "child" || pts[0].Value != 25 {
			t.Errorf("invoke_agent.input_tokens = %+v, want only child=25", pts)
		}
	})

	t.Run("mid-turn env flip does not change gating for active workflow", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "")
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		root := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "root"}
		wfCtx, wfSpan := StartInvocationSpan(t.Context(), root, "s1")

		// Flip env on mid-turn; root workflow already snapshotted off.
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")

		agentCtx, agentSpan := startAgentSpan(wfCtx, ictx, root)
		runMockInference(agentCtx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 10, CandidatesTokenCount: 5}, nil)
		agentSpan.End()

		nestedCtx, nestedSpan := startInvokeWorkflowSpan(wfCtx, "nested", "s1")
		runMockInference(nestedCtx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 5, CandidatesTokenCount: 2}, nil)
		nestedSpan.End()

		wfSpan.End()

		if names := experimentalMetricNames(collectMetrics(t, reader)); len(names) != 0 {
			t.Errorf("mid-turn env flip emitted %v, want none", names)
		}
	})

	t.Run("omits empty agent and workflow names", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		wfCtx, wfSpan := startInvokeWorkflowSpan(t.Context(), "", "s1")
		unnamed := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: ""}
		aCtx, aSpan := startAgentSpan(wfCtx, ictx, unnamed)
		runMockInference(aCtx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 10, CandidatesTokenCount: 5}, nil)
		aSpan.End()
		wfSpan.End()

		got := collectMetrics(t, reader)
		if pts := got["adk.experimental.invoke_agent.input_tokens"]; len(pts) != 1 || len(pts[0].Attrs) != 0 {
			t.Errorf("empty agent attrs = %+v, want empty map", pts)
		}
		if pts := got["adk.experimental.invoke_workflow.input_tokens"]; len(pts) != 1 || len(pts[0].Attrs) != 0 {
			t.Errorf("empty workflow attrs = %+v, want empty map", pts)
		}
	})

	t.Run("flushes tokens on agent error without error.type and isolates nested LLM agents", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		outer := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "outer"}
		inner := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "inner"}

		outerCtx, outerSpan := startAgentSpan(t.Context(), ictx, outer)
		runMockInference(outerCtx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 80, CandidatesTokenCount: 20}, nil)

		innerCtx, innerSpan := startAgentSpan(outerCtx, ictx, inner)
		runMockInference(innerCtx, &genai.GenerateContentResponseUsageMetadata{CandidatesTokenCount: 15}, nil)
		innerSpan.RecordError(errors.New("inner failed"))
		innerSpan.End()

		outerSpan.RecordError(errors.New("outer failed"))
		outerSpan.End()

		got := collectMetrics(t, reader)
		pts := got["adk.experimental.invoke_agent.total_tokens"]
		if len(pts) != 2 {
			t.Fatalf("invoke_agent.total_tokens = %+v, want 2 points", pts)
		}
		gotByAgent := map[string]metricPoint{}
		for _, p := range pts {
			if _, hasErr := p.Attrs[semconv.ErrorTypeKey]; hasErr {
				t.Errorf("invoke_agent.total_tokens unexpectedly carried error.type: %+v", p)
			}
			gotByAgent[p.Attrs[semconv.GenAIAgentNameKey]] = p
		}
		if gotByAgent["outer"].Value != 100 {
			t.Errorf("outer total_tokens = %v, want 100 (inner must not leak into outer)", gotByAgent["outer"].Value)
		}
		if gotByAgent["inner"].Value != 15 {
			t.Errorf("inner total_tokens = %v, want 15", gotByAgent["inner"].Value)
		}
	})
}

func TestExperimentalWorkflowRollups_NestingAndIsolation(t *testing.T) {
	t.Run("three-level nested workflows roll up inclusively and propagate root_agent.name", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		outerWf := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "outer_wf"}
		midWf := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "mid_wf"}
		innerWf := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "inner_wf"}
		emptyWf := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "empty_wf"}
		agentA := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "agent_a"}
		agentB := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "agent_b"}

		rootCtx, rootSpan := StartInvocationSpan(t.Context(), outerWf, "s1")
		wfCtx, ownedSpan := startAgentSpan(rootCtx, ictx, outerWf)
		defer ownedSpan.End()

		// Direct agent inside outer_wf.
		aCtx, aSpan := startAgentSpan(wfCtx, ictx, agentA)
		runMockInference(aCtx, &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:        100,
			ToolUsePromptTokenCount: 10,
			CandidatesTokenCount:    20,
			ThoughtsTokenCount:      5,
			CachedContentTokenCount: 30,
		}, nil)
		runMockTool(aCtx, "transfer_to_agent", agentA.Name())
		aSpan.End()

		// Two-deep nested workflow (outer_wf -> mid_wf -> inner_wf) with an agent + compactions at the leaf.
		midCtx, midSpan := startAgentSpan(wfCtx, ictx, midWf)
		innerCtx, innerSpan := startAgentSpan(midCtx, ictx, innerWf)
		bCtx, bSpan := startAgentSpan(innerCtx, ictx, agentB)
		runMockInference(bCtx, &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:        60,
			CandidatesTokenCount:    12,
			ThoughtsTokenCount:      3,
			CachedContentTokenCount: 20,
		}, nil)
		runMockTool(bCtx, "lookup", agentB.Name())
		CountCompaction(bCtx)
		CountCompaction(bCtx)
		bSpan.End()
		innerSpan.End()
		midSpan.End()

		// Nested workflow with no LLM calls: emits 0 counts (Count==1), omits token histograms.
		_, emptySpan := startAgentSpan(wfCtx, ictx, emptyWf)
		emptySpan.End()

		// Post-invocation compaction in outer_wf.
		CountCompaction(wfCtx)
		rootSpan.End()

		got := collectMetrics(t, reader)

		// Per-agent tokens stay exclusive.
		agentIn := got["adk.experimental.invoke_agent.input_tokens"]
		if len(agentIn) != 2 {
			t.Fatalf("invoke_agent.input_tokens = %+v, want 2 points", agentIn)
		}
		if p := findPointByAttrs(t, agentIn, map[attribute.Key]string{semconv.GenAIAgentNameKey: "agent_a"}); p.Value != 110 {
			t.Errorf("agent_a input_tokens = %v, want 110", p.Value)
		}
		if p := findPointByAttrs(t, agentIn, map[attribute.Key]string{semconv.GenAIAgentNameKey: "agent_b"}); p.Value != 60 {
			t.Errorf("agent_b input_tokens = %v, want 60", p.Value)
		}

		outerAttrs := map[attribute.Key]string{
			adkExperimentalRootAgentName: "outer_wf",
			genAIWorkflowName:            "outer_wf",
		}
		midAttrs := map[attribute.Key]string{
			adkExperimentalRootAgentName: "outer_wf",
			genAIWorkflowName:            "mid_wf",
			genAIWorkflowNested:          "true",
		}
		innerAttrs := map[attribute.Key]string{
			adkExperimentalRootAgentName: "outer_wf",
			genAIWorkflowName:            "inner_wf",
			genAIWorkflowNested:          "true",
		}
		emptyAttrs := map[attribute.Key]string{
			adkExperimentalRootAgentName: "outer_wf",
			genAIWorkflowName:            "empty_wf",
			genAIWorkflowNested:          "true",
		}

		// Token histograms: outer (inclusive), mid (inclusive), inner (own); empty_wf omitted.
		wantWorkflowTokens := map[string]struct{ outer, mid, inner float64 }{
			"adk.experimental.invoke_workflow.input_tokens":            {170, 60, 60},
			"adk.experimental.invoke_workflow.output_tokens":           {40, 15, 15},
			"adk.experimental.invoke_workflow.total_tokens":            {210, 75, 75},
			"adk.experimental.invoke_workflow.cache_read.input_tokens": {50, 20, 20},
			"adk.experimental.invoke_workflow.reasoning.output_tokens": {8, 3, 3},
			"adk.experimental.invoke_workflow.tool.input_tokens":       {10, 0, 0},
		}
		for name, want := range wantWorkflowTokens {
			pts := got[name]
			if len(pts) != 3 {
				t.Fatalf("%s: got %d points (%+v), want 3 (empty_wf omitted)", name, len(pts), pts)
			}
			if p := findPointByAttrs(t, pts, outerAttrs); p.Count != 1 || p.Value != want.outer {
				t.Errorf("%s outer = %+v, want count=1 value=%v", name, p, want.outer)
			}
			if p := findPointByAttrs(t, pts, midAttrs); p.Count != 1 || p.Value != want.mid {
				t.Errorf("%s mid = %+v, want count=1 value=%v", name, p, want.mid)
			}
			if p := findPointByAttrs(t, pts, innerAttrs); p.Count != 1 || p.Value != want.inner {
				t.Errorf("%s inner = %+v, want count=1 value=%v", name, p, want.inner)
			}
		}

		// Call & compaction counts: all 4 workflows emit once (Count==1), including zeros for empty_wf.
		wantWorkflowCounts := map[string]struct{ outer, mid, inner, empty float64 }{
			"adk.experimental.invoke_workflow.inference_calls": {2, 1, 1, 0},
			"adk.experimental.invoke_workflow.tool_calls":      {2, 1, 1, 0},
			"adk.experimental.invoke_workflow.compactions":     {3, 2, 2, 0},
		}
		for name, want := range wantWorkflowCounts {
			pts := got[name]
			if len(pts) != 4 {
				t.Fatalf("%s: got %d points (%+v), want 4", name, len(pts), pts)
			}
			if p := findPointByAttrs(t, pts, outerAttrs); p.Count != 1 || p.Value != want.outer {
				t.Errorf("%s outer = %+v, want count=1 value=%v", name, p, want.outer)
			}
			if p := findPointByAttrs(t, pts, midAttrs); p.Count != 1 || p.Value != want.mid {
				t.Errorf("%s mid = %+v, want count=1 value=%v", name, p, want.mid)
			}
			if p := findPointByAttrs(t, pts, innerAttrs); p.Count != 1 || p.Value != want.inner {
				t.Errorf("%s inner = %+v, want count=1 value=%v", name, p, want.inner)
			}
			if p := findPointByAttrs(t, pts, emptyAttrs); p.Count != 1 || p.Value != want.empty {
				t.Errorf("%s empty = %+v, want count=1 value=%v", name, p, want.empty)
			}
		}
	})

	t.Run("nested StartInvocationSpan clears caller agent scope and rolls into outer workflow", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		parent := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "parent"}
		child := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "child"}

		wfCtx, wfSpan := StartInvocationSpan(t.Context(), parent, "s1")
		parentCtx, parentSpan := startAgentSpan(wfCtx, ictx, parent)
		runMockInference(parentCtx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 100, CandidatesTokenCount: 20}, nil)

		// Nested runner (e.g. AgentTool): clears parent's agent scope, keeps outer workflow scope.
		nestedCtx, nestedSpan := StartInvocationSpan(parentCtx, child, "sub")
		// Any direct call before child's span must not charge parent's agent scope.
		runMockTool(nestedCtx, "stray_tool", "nested")
		childCtx, childSpan := startAgentSpan(nestedCtx, ictx, child)
		runMockInference(childCtx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 50, CandidatesTokenCount: 10}, nil)
		childSpan.End()
		nestedSpan.End()

		parentSpan.End()
		wfSpan.End()

		got := collectMetrics(t, reader)
		if p := findPointByAttrs(t, got["gen_ai.invoke_agent.tool_calls"], map[attribute.Key]string{
			semconv.GenAIOperationNameKey: "invoke_agent",
			semconv.GenAIAgentNameKey:     "parent",
		}); p.Value != 0 {
			t.Errorf("parent tool_calls = %v, want 0 (nested runner must not leak into parent agent)", p.Value)
		}
		if p := findPointByAttrs(t, got["adk.experimental.invoke_agent.input_tokens"], map[attribute.Key]string{semconv.GenAIAgentNameKey: "parent"}); p.Value != 100 {
			t.Errorf("parent input_tokens = %v, want 100", p.Value)
		}
		if p := findPointByAttrs(t, got["adk.experimental.invoke_agent.input_tokens"], map[attribute.Key]string{semconv.GenAIAgentNameKey: "child"}); p.Value != 50 {
			t.Errorf("child input_tokens = %v, want 50", p.Value)
		}
		wfIn := got["adk.experimental.invoke_workflow.input_tokens"]
		if len(wfIn) != 1 || wfIn[0].Value != 150 {
			t.Errorf("invoke_workflow.input_tokens = %+v, want single outer point=150", wfIn)
		}
		wfTools := got["adk.experimental.invoke_workflow.tool_calls"]
		if len(wfTools) != 1 || wfTools[0].Value != 1 {
			t.Errorf("invoke_workflow.tool_calls = %+v, want 1", wfTools)
		}
	})

	t.Run("legacy schema emits agent tokens and marks nested experimental workflows", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		t.Setenv(adkTelemetrySchemaVersionOptIn, otelSemconv136)
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		a := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "agent_v1"}
		invCtx, invSpan := StartInvocationSpan(t.Context(), a, "s1")
		aCtx, aSpan := startAgentSpan(invCtx, ictx, a)
		runMockInference(aCtx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 30, CandidatesTokenCount: 10}, nil)
		aSpan.End()
		invSpan.End()

		got := collectMetrics(t, reader)
		if pts := got["adk.experimental.invoke_agent.input_tokens"]; len(pts) != 1 || pts[0].Value != 30 {
			t.Errorf("legacy invoke_agent.input_tokens = %+v, want 30", pts)
		}
		if pts := got["adk.experimental.invoke_workflow.input_tokens"]; len(pts) != 0 {
			t.Errorf("legacy non-workflow emitted invoke_workflow.input_tokens = %+v, want none", pts)
		}

		// Explicit workflow nesting under legacy schema still marks gen_ai.workflow.nested on experimental metrics.
		reader = setupTestMeter(t)
		outerCtx, outerSpan := startInvokeWorkflowSpan(t.Context(), "outer", "s1")
		innerCtx, innerSpan := startInvokeWorkflowSpan(outerCtx, "inner", "s1")
		runMockInference(innerCtx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 12, CandidatesTokenCount: 4}, nil)
		innerSpan.End()
		outerSpan.End()

		got = collectMetrics(t, reader)
		p := findPointByAttrs(t, got["adk.experimental.invoke_workflow.input_tokens"], map[attribute.Key]string{
			adkExperimentalRootAgentName: "outer",
			genAIWorkflowName:            "inner",
			genAIWorkflowNested:          "true",
		})
		if p.Value != 12 {
			t.Errorf("legacy nested workflow input_tokens = %v, want 12", p.Value)
		}
		if pts := got["adk.experimental.invoke_workflow.compactions"]; len(pts) != 0 {
			t.Errorf("legacy workflow emitted invoke_workflow.compactions = %+v, want none", pts)
		}
	})

	t.Run("concurrent accumulation is race-free", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		_ = ictx.Session() // initialize lazy test session before concurrent reads
		root := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeParallelAgent}, name: "parallel"}
		wfCtx, wfSpan := StartInvocationSpan(t.Context(), root, "s1")

		const workers = 8
		var wg sync.WaitGroup
		for range workers {
			wg.Go(func() {
				a := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "branch"}
				aCtx, aSpan := startAgentSpan(wfCtx, ictx, a)
				runMockInference(aCtx, &genai.GenerateContentResponseUsageMetadata{
					PromptTokenCount:        10,
					ToolUsePromptTokenCount: 2,
					CandidatesTokenCount:    5,
					ThoughtsTokenCount:      1,
					CachedContentTokenCount: 3,
				}, nil)
				runMockTool(aCtx, "t", "branch")
				CountCompaction(aCtx)
				CountCompaction(aCtx)
				aSpan.End()
			})
		}
		wg.Wait()
		wfSpan.End()

		got := collectMetrics(t, reader)
		want := map[string]float64{
			"adk.experimental.invoke_workflow.input_tokens":            workers * 12,
			"adk.experimental.invoke_workflow.output_tokens":           workers * 6,
			"adk.experimental.invoke_workflow.total_tokens":            workers * 18,
			"adk.experimental.invoke_workflow.cache_read.input_tokens": workers * 3,
			"adk.experimental.invoke_workflow.reasoning.output_tokens": workers * 1,
			"adk.experimental.invoke_workflow.tool.input_tokens":       workers * 2,
			"adk.experimental.invoke_workflow.inference_calls":         workers,
			"adk.experimental.invoke_workflow.tool_calls":              workers,
			"adk.experimental.invoke_workflow.compactions":             workers * 2,
		}
		for name, wantVal := range want {
			pts := got[name]
			if len(pts) != 1 || pts[0].Count != 1 || pts[0].Value != wantVal {
				t.Errorf("%s = %+v, want count=1 value=%v", name, pts, wantVal)
			}
		}
	})

	t.Run("skill load metrics roll up across agent and nested workflow while omitting resource loads and delegators", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
		t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		outerWf := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "outer_wf"}
		innerWf := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeWorkflowAgent}, name: "inner_wf"}
		seq := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeSequentialAgent}, name: "seq"}
		specialist := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "specialist"}
		idle := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "idle"}

		rootCtx, rootSpan := StartInvocationSpan(t.Context(), outerWf, "s1")
		wfCtx, ownedSpan := startAgentSpan(rootCtx, ictx, outerWf)
		defer ownedSpan.End()

		seqCtx, seqSpan := startAgentSpan(wfCtx, ictx, seq)
		specCtx, specSpan := startAgentSpan(seqCtx, ictx, specialist)

		// Confirmed load_skill.
		okCtx, okSpan := StartExecuteToolSpan(specCtx, StartExecuteToolSpanParams{ToolName: "load_skill", AgentName: "specialist"})
		sc := toolscope.FromContext(okCtx)
		sc.TrackSkillLoad("weather-report")
		sc.ConfirmSkillLoad("weather-report", "Formats weather.")
		okSpan.End()

		// Failed unconfirmed load_skill.
		failCtx, failSpan := StartExecuteToolSpan(specCtx, StartExecuteToolSpanParams{ToolName: "load_skill", AgentName: "specialist"})
		toolscope.FromContext(failCtx).TrackSkillLoad("hallucinated-skill")
		failSpan.RecordError(errortype.With(errors.New("not found"), "SKILL_NOT_FOUND"))
		failSpan.End()

		// Resource load must not count as a skill load.
		resCtx, resSpan := StartExecuteToolSpan(specCtx, StartExecuteToolSpanParams{ToolName: "load_skill_resource", AgentName: "specialist"})
		toolscope.FromContext(resCtx).TrackSkillResourceLoad("weather-report", "references/units.md")
		resSpan.End()

		specSpan.End()
		seqSpan.End()

		// Nested workflow with an agent that makes 0 skill loads.
		innerCtx, innerSpan := startAgentSpan(wfCtx, ictx, innerWf)
		_, idleSpan := startAgentSpan(innerCtx, ictx, idle)
		idleSpan.End()
		innerSpan.End()

		rootSpan.End()

		got := collectMetrics(t, reader)

		// Per-agent skill loads: specialist=2, idle=0, seq omitted.
		agentSkillPts := got["adk.experimental.invoke_agent.skill.loads"]
		if len(agentSkillPts) != 2 {
			t.Fatalf("invoke_agent.skill.loads = %+v, want 2 points (specialist=2, idle=0; seq omitted)", agentSkillPts)
		}
		if p := findPointByAttrs(t, agentSkillPts, map[attribute.Key]string{semconv.GenAIAgentNameKey: "specialist"}); p.Value != 2 {
			t.Errorf("specialist skill loads = %v, want 2", p.Value)
		}
		if p := findPointByAttrs(t, agentSkillPts, map[attribute.Key]string{semconv.GenAIAgentNameKey: "idle"}); p.Value != 0 {
			t.Errorf("idle skill loads = %v, want 0", p.Value)
		}

		// Per-workflow skill loads: outer=2, inner=0 (nested).
		wfSkillPts := got["adk.experimental.invoke_workflow.skill.loads"]
		if len(wfSkillPts) != 2 {
			t.Fatalf("invoke_workflow.skill.loads = %+v, want 2 points", wfSkillPts)
		}
		if p := findPointByAttrs(t, wfSkillPts, map[attribute.Key]string{
			adkExperimentalRootAgentName: "outer_wf",
			genAIWorkflowName:            "outer_wf",
		}); p.Value != 2 {
			t.Errorf("outer_wf skill loads = %v, want 2", p.Value)
		}
		if p := findPointByAttrs(t, wfSkillPts, map[attribute.Key]string{
			adkExperimentalRootAgentName: "outer_wf",
			genAIWorkflowName:            "inner_wf",
			genAIWorkflowNested:          "true",
		}); p.Value != 0 {
			t.Errorf("inner_wf skill loads = %v, want 0", p.Value)
		}

		// Skill loads counter: 1 confirmed + 1 hallucinated with error.type.
		counterPts := got["adk.experimental.skill.loads"]
		if len(counterPts) != 2 {
			t.Fatalf("adk.experimental.skill.loads = %+v, want 2 points", counterPts)
		}
		if p := findPointByAttrs(t, counterPts, map[attribute.Key]string{
			semconv.GenAIAgentNameKey: "specialist",
			skillNameAttr:             "weather-report",
		}); p.Value != 1 {
			t.Errorf("confirmed skill.loads = %v, want 1", p.Value)
		}
		if p := findPointByAttrs(t, counterPts, map[attribute.Key]string{
			semconv.GenAIAgentNameKey: "specialist",
			skillNameAttr:             "<hallucinated>",
			semconv.ErrorTypeKey:      "SKILL_NOT_FOUND",
		}); p.Value != 1 {
			t.Errorf("hallucinated skill.loads = %v, want 1", p.Value)
		}
	})

	t.Run("canceled unconfirmed load_skill bounds skill name without error.type", func(t *testing.T) {
		t.Setenv(telemetryenv.ExperimentalTelemetry, "")
		t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "skills")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		tCtx, tSpan := StartExecuteToolSpan(t.Context(), StartExecuteToolSpanParams{ToolName: "load_skill", AgentName: "specialist"})
		toolscope.FromContext(tCtx).TrackSkillLoad("weather-report")
		tSpan.RecordError(context.Canceled)
		tSpan.End()

		pts := collectMetrics(t, reader)["adk.experimental.skill.loads"]
		if len(pts) != 1 {
			t.Fatalf("adk.experimental.skill.loads = %+v, want 1 point", pts)
		}
		if diff := cmp.Diff(map[attribute.Key]string{
			semconv.GenAIAgentNameKey: "specialist",
			skillNameAttr:             "<hallucinated>",
		}, pts[0].Attrs); diff != "" {
			t.Errorf("canceled skill.loads attrs mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestSkillLoadMetricsWhenSpanSampledOut(t *testing.T) {
	t.Setenv(telemetryenv.ExperimentalTelemetry, "")
	t.Setenv(telemetryenv.ExperimentalTelemetryFeatures, "workflow,skills")
	t.Setenv(adkTelemetrySchemaVersionOptIn, "otel_semconv_1_44")
	OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.NeverSample())))
	reader := setupTestMeter(t)

	ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
	root := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: "specialist"}

	wfCtx, wfSpan := StartInvocationSpan(t.Context(), root, "s1")
	agentCtx, agentSpan := startAgentSpan(wfCtx, ictx, root)
	toolCtx, toolSpan := StartExecuteToolSpan(agentCtx, StartExecuteToolSpanParams{
		ToolName:  "load_skill",
		AgentName: root.Name(),
	})
	sc := toolscope.FromContext(toolCtx)
	sc.TrackSkillLoad("weather-report")
	sc.ConfirmSkillLoad("weather-report", "Formats weather.")
	toolSpan.End()
	agentSpan.End()
	wfSpan.End()

	got := collectMetrics(t, reader)
	for _, name := range []string{
		"adk.experimental.skill.loads",
		"adk.experimental.invoke_agent.skill.loads",
		"adk.experimental.invoke_workflow.skill.loads",
	} {
		pts := got[name]
		if len(pts) != 1 || pts[0].Value != 1 {
			t.Errorf("%s = %+v, want 1 point with value 1 when tracing is sampled out", name, pts)
		}
	}
}
