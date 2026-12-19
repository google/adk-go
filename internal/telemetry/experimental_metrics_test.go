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
	"testing"

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/attribute"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"google.golang.org/genai"

	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/model"
)

const (
	experimentalTelemetryEnvVar         = "ADK_EXPERIMENTAL_TELEMETRY"
	experimentalTelemetryFeaturesEnvVar = "ADK_EXPERIMENTAL_TELEMETRY_FEATURES"
)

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

func TestExperimentalMetrics_FeatureGates(t *testing.T) {
	agentTokenMetrics := []string{
		"adk.experimental.invoke_agent.cache_read.input_tokens",
		"adk.experimental.invoke_agent.input_tokens",
		"adk.experimental.invoke_agent.output_tokens",
		"adk.experimental.invoke_agent.reasoning.output_tokens",
		"adk.experimental.invoke_agent.tool.input_tokens",
		"adk.experimental.invoke_agent.total_tokens",
	}

	tests := []struct {
		name     string
		blanket  string
		features string
		want     []string
	}{
		{name: "off by default"},
		{name: "blanket true enables agent tokens", blanket: "true", want: agentTokenMetrics},
		{name: "blanket 1 enables agent tokens", blanket: "1", want: agentTokenMetrics},
		{name: "token_usage enables agent tokens", features: "token_usage", want: agentTokenMetrics},
		{
			name:     "blanket false keeps named feature enabled",
			blanket:  "false",
			features: "token_usage",
			want:     agentTokenMetrics,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(experimentalTelemetryEnvVar, tc.blanket)
			t.Setenv(experimentalTelemetryFeaturesEnvVar, tc.features)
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
			agentSpan.End()
			wfSpan.End()

			got := experimentalMetricNames(collectMetrics(t, reader))
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("experimental metrics mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestExperimentalAgentTokenRollup(t *testing.T) {
	t.Run("sums multiple calls and derives total", func(t *testing.T) {
		t.Setenv(experimentalTelemetryEnvVar, "")
		t.Setenv(experimentalTelemetryFeaturesEnvVar, "token_usage")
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
		t.Setenv(experimentalTelemetryEnvVar, "true")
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
		t.Setenv(experimentalTelemetryEnvVar, "true")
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

	t.Run("omits empty agent name", func(t *testing.T) {
		t.Setenv(experimentalTelemetryEnvVar, "true")
		setupTestTracer(t)
		reader := setupTestMeter(t)

		ictx := &fakeInvocationContext{t: t, sessionID: "s1", invocationID: "inv1"}
		unnamed := &fakeAgent{State: agentinternal.State{AgentType: agentinternal.TypeLLMAgent}, name: ""}
		aCtx, aSpan := startAgentSpan(t.Context(), ictx, unnamed)
		runMockInference(aCtx, &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 10, CandidatesTokenCount: 5}, nil)
		aSpan.End()

		got := collectMetrics(t, reader)
		if pts := got["adk.experimental.invoke_agent.input_tokens"]; len(pts) != 1 || len(pts[0].Attrs) != 0 {
			t.Errorf("empty agent attrs = %+v, want empty map", pts)
		}
	})

	t.Run("legacy schema emits agent tokens", func(t *testing.T) {
		t.Setenv(experimentalTelemetryEnvVar, "true")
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
	})

	t.Run("flushes tokens on agent error without error.type and isolates nested LLM agents", func(t *testing.T) {
		t.Setenv(experimentalTelemetryEnvVar, "true")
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
