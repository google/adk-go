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

package functionaltest_test

import (
	"context"
	"iter"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

type expMetricsModel struct {
	responses []*genai.Content
	usage     []*genai.GenerateContentResponseUsageMetadata
	calls     atomic.Int32
}

func (m *expMetricsModel) Name() string                     { return "mock" }
func (m *expMetricsModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *expMetricsModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	idx := int(m.calls.Add(1)) - 1
	return func(yield func(*model.LLMResponse, error) bool) {
		var content *genai.Content
		if idx < len(m.responses) {
			content = m.responses[idx]
		}
		var u *genai.GenerateContentResponseUsageMetadata
		if idx < len(m.usage) {
			u = m.usage[idx]
		}
		yield(&model.LLMResponse{
			Content:       content,
			UsageMetadata: u,
			FinishReason:  genai.FinishReasonStop,
		}, nil)
	}
}

type runnerMetricPoint struct {
	Attrs map[string]string
	Sum   int64
	Count uint64
}

func collectIntHistograms(t *testing.T, reader *sdkmetric.ManualReader) map[string][]runnerMetricPoint {
	t.Helper()
	var rm metricdata.ResourceMetrics
	if err := reader.Collect(t.Context(), &rm); err != nil {
		t.Fatal(err)
	}
	out := map[string][]runnerMetricPoint{}
	for _, sm := range rm.ScopeMetrics {
		for _, m := range sm.Metrics {
			h, ok := m.Data.(metricdata.Histogram[int64])
			if !ok {
				continue
			}
			for _, p := range h.DataPoints {
				attrs := make(map[string]string, p.Attributes.Len())
				for _, kv := range p.Attributes.ToSlice() {
					attrs[string(kv.Key)] = kv.Value.Emit()
				}
				out[m.Name] = append(out[m.Name], runnerMetricPoint{
					Attrs: attrs,
					Sum:   p.Sum,
					Count: p.Count,
				})
			}
		}
	}
	return out
}

func findRunnerPoint(t *testing.T, pts []runnerMetricPoint, wantAttrs map[string]string) runnerMetricPoint {
	t.Helper()
	for _, p := range pts {
		if cmp.Equal(wantAttrs, p.Attrs) {
			return p
		}
	}
	t.Fatalf("no point matching %v in %+v", wantAttrs, pts)
	return runnerMetricPoint{}
}

func drainRun(t *testing.T, seq iter.Seq2[*session.Event, error]) {
	t.Helper()
	for _, err := range seq {
		if err != nil {
			t.Fatalf("Run error: %v", err)
		}
	}
}

func TestExperimentalMetrics_ParallelAgent(t *testing.T) {
	t.Setenv("ADK_EXPERIMENTAL_TELEMETRY", "true")
	t.Setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", "otel_semconv_1_44")
	telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(tracetest.NewInMemoryExporter())))
	reader := sdkmetric.NewManualReader()
	telemetry.OverrideMeterForTesting(t, sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader)))

	branch := func(name string, in, out int32) agent.Agent {
		a, err := llmagent.New(llmagent.Config{
			Name: name,
			Model: &expMetricsModel{
				responses: []*genai.Content{genai.NewContentFromText(name, genai.RoleModel)},
				usage: []*genai.GenerateContentResponseUsageMetadata{
					{PromptTokenCount: in, CandidatesTokenCount: out},
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	par, err := parallelagent.New(parallelagent.Config{
		AgentConfig: agent.Config{
			Name:      "fanout",
			SubAgents: []agent.Agent{branch("b1", 40, 10), branch("b2", 60, 15)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             par,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	drainRun(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}))

	got := collectIntHistograms(t, reader)
	agentIn := got["adk.experimental.invoke_agent.input_tokens"]
	if len(agentIn) != 2 {
		t.Fatalf("invoke_agent.input_tokens = %+v, want 2 points (pure delegator fanout omitted)", agentIn)
	}
	if p := findRunnerPoint(t, agentIn, map[string]string{"gen_ai.agent.name": "b1"}); p.Sum != 40 {
		t.Errorf("b1 input_tokens = %d, want 40", p.Sum)
	}
	if p := findRunnerPoint(t, agentIn, map[string]string{"gen_ai.agent.name": "b2"}); p.Sum != 60 {
		t.Errorf("b2 input_tokens = %d, want 60", p.Sum)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_agent.output_tokens"], map[string]string{"gen_ai.agent.name": "b1"}); p.Sum != 10 {
		t.Errorf("b1 output_tokens = %d, want 10", p.Sum)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_agent.output_tokens"], map[string]string{"gen_ai.agent.name": "b2"}); p.Sum != 15 {
		t.Errorf("b2 output_tokens = %d, want 15", p.Sum)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_agent.total_tokens"], map[string]string{"gen_ai.agent.name": "b1"}); p.Sum != 50 {
		t.Errorf("b1 total_tokens = %d, want 50", p.Sum)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_agent.total_tokens"], map[string]string{"gen_ai.agent.name": "b2"}); p.Sum != 75 {
		t.Errorf("b2 total_tokens = %d, want 75", p.Sum)
	}
}
