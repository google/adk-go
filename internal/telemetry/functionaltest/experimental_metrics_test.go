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
	"time"

	"github.com/google/go-cmp/cmp"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/telemetry/telemetryenv"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
	"google.golang.org/adk/v2/workflow"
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

func setupExperimentalTelemetry(t *testing.T) *sdkmetric.ManualReader {
	t.Helper()
	t.Setenv(telemetryenv.ExperimentalTelemetry, "true")
	t.Setenv(telemetryenv.SchemaVersionOptIn, "otel_semconv_1_44")
	telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(tracetest.NewInMemoryExporter())))
	reader := sdkmetric.NewManualReader()
	telemetry.OverrideMeterForTesting(t, sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader)))
	return reader
}

type fixedSummarizer struct {
	text string
}

func (s fixedSummarizer) SummarizeEvents(context.Context, []*session.Event) (compaction.SummarizeResult, error) {
	return compaction.SummarizeResult{
		Content: genai.NewContentFromText(s.text, genai.RoleModel),
	}, nil
}

func TestExperimentalMetrics_RunnerCompaction(t *testing.T) {
	seedSession := func(t *testing.T, svc session.Service, appName, userID string, promptTokens int32) session.Session {
		t.Helper()
		created, err := svc.Create(t.Context(), &session.CreateRequest{AppName: appName, UserID: userID})
		if err != nil {
			t.Fatal(err)
		}
		sess := created.Session
		base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
		for i := range 2 {
			invID := "seed-" + string(rune('a'+i))
			u := session.NewEvent(t.Context(), invID)
			u.Author = "user"
			u.Timestamp = base.Add(time.Duration(i*2+1) * time.Second)
			u.Content = genai.NewContentFromText("q", genai.RoleUser)
			if err := svc.AppendEvent(t.Context(), sess, u); err != nil {
				t.Fatal(err)
			}
			m := session.NewEvent(t.Context(), invID)
			m.Author = "assistant"
			m.Timestamp = base.Add(time.Duration(i*2+2) * time.Second)
			m.Content = genai.NewContentFromText("a", genai.RoleModel)
			if promptTokens > 0 {
				m.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: promptTokens}
			}
			if err := svc.AppendEvent(t.Context(), sess, m); err != nil {
				t.Fatal(err)
			}
		}
		return sess
	}

	newAssistant := func(t *testing.T) agent.Agent {
		t.Helper()
		a, err := llmagent.New(llmagent.Config{
			Name: "assistant",
			Model: &expMetricsModel{
				responses: []*genai.Content{genai.NewContentFromText("reply", genai.RoleModel)},
				usage: []*genai.GenerateContentResponseUsageMetadata{
					{PromptTokenCount: 20, CandidatesTokenCount: 5},
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		return a
	}

	tests := []struct {
		name         string
		buildAgent   func(t *testing.T) agent.Agent
		wantRoot     string
		earlyBreak   bool
		promptTokens int32
		cfg          *compaction.Config
	}{
		{
			name:       "sliding window full drain",
			buildAgent: newAssistant,
			wantRoot:   "assistant",
			cfg: &compaction.Config{
				CompactionInterval: 2,
				Summarizer:         fixedSummarizer{text: "summary"},
			},
		},
		{
			name:       "sliding window early consumer break",
			buildAgent: newAssistant,
			wantRoot:   "assistant",
			earlyBreak: true,
			cfg: &compaction.Config{
				CompactionInterval: 2,
				Summarizer:         fixedSummarizer{text: "summary"},
			},
		},
		{
			name: "sliding window non-LLM root",
			buildAgent: func(t *testing.T) agent.Agent {
				seq, err := sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{
						Name:      "pipeline",
						SubAgents: []agent.Agent{newAssistant(t)},
					},
				})
				if err != nil {
					t.Fatal(err)
				}
				return seq
			},
			wantRoot: "pipeline",
			cfg: &compaction.Config{
				CompactionInterval: 2,
				Summarizer:         fixedSummarizer{text: "summary"},
			},
		},
		{
			name:         "tail retention mid-invocation",
			buildAgent:   newAssistant,
			wantRoot:     "assistant",
			promptTokens: 500,
			cfg: &compaction.Config{
				TokenThreshold:     300,
				EventRetentionSize: 1,
				Summarizer:         fixedSummarizer{text: "summary"},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reader := setupExperimentalTelemetry(t)
			svc := session.InMemoryService()
			sess := seedSession(t, svc, "app", "u", tc.promptTokens)
			r, err := runner.New(runner.Config{
				AppName:        "app",
				Agent:          tc.buildAgent(t),
				SessionService: svc,
				Compaction:     tc.cfg,
			})
			if err != nil {
				t.Fatal(err)
			}

			for _, err := range r.Run(t.Context(), "u", sess.ID(), genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("Run error: %v", err)
				}
				if tc.earlyBreak {
					break
				}
			}

			got := collectIntHistograms(t, reader)
			wantAttrs := map[string]string{
				"adk.experimental.root_agent.name": tc.wantRoot,
				"gen_ai.workflow.name":             tc.wantRoot,
			}
			if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.compactions"], wantAttrs); p.Sum != 1 || p.Count != 1 {
				t.Errorf("compactions = %+v, want sum=1 count=1", p)
			}
		})
	}

	t.Run("workflowagent root omits compactions under legacy schema rather than emitting zero", func(t *testing.T) {
		for _, schema := range []string{"otel_semconv_1_44", "otel_semconv_1_36"} {
			t.Run(schema, func(t *testing.T) {
				reader := setupExperimentalTelemetry(t)
				t.Setenv(telemetryenv.SchemaVersionOptIn, schema)

				node, err := workflow.NewAgentNode(newAssistant(t), workflow.NodeConfig{})
				if err != nil {
					t.Fatal(err)
				}
				wf, err := workflowagent.New(workflowagent.Config{
					Name:  "wf_root",
					Edges: workflow.Chain(workflow.Start, node),
				})
				if err != nil {
					t.Fatal(err)
				}

				svc := session.InMemoryService()
				sess := seedSession(t, svc, "app", "u", 0)
				r, err := runner.New(runner.Config{
					AppName:        "app",
					Agent:          wf,
					SessionService: svc,
					Compaction: &compaction.Config{
						CompactionInterval: 2,
						Summarizer:         fixedSummarizer{text: "summary"},
					},
				})
				if err != nil {
					t.Fatal(err)
				}
				drainRun(t, r.Run(t.Context(), "u", sess.ID(), genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}))

				// Confirm sliding-window compaction actually stored a summary under both schemas.
				stored, err := svc.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u", SessionID: sess.ID()})
				if err != nil {
					t.Fatal(err)
				}
				var storedCompactions int
				for ev := range stored.Session.Events().All() {
					if ev.Actions.Compaction != nil {
						storedCompactions++
					}
				}
				if storedCompactions != 1 {
					t.Fatalf("stored compaction events = %d, want 1", storedCompactions)
				}

				got := collectIntHistograms(t, reader)
				pts := got["adk.experimental.invoke_workflow.compactions"]
				if schema == "otel_semconv_1_36" {
					if len(pts) != 0 {
						t.Errorf("legacy schema emitted invoke_workflow.compactions = %+v, want none", pts)
					}
					return
				}
				wantAttrs := map[string]string{
					"adk.experimental.root_agent.name": "wf_root",
					"gen_ai.workflow.name":             "wf_root",
				}
				if p := findRunnerPoint(t, pts, wantAttrs); p.Sum != 1 || p.Count != 1 {
					t.Errorf("compactions = %+v, want sum=1 count=1", p)
				}
			})
		}
	})
}

func TestExperimentalMetrics_ParallelAgent(t *testing.T) {
	reader := setupExperimentalTelemetry(t)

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
	wfAttrs := map[string]string{
		"adk.experimental.root_agent.name": "fanout",
		"gen_ai.workflow.name":             "fanout",
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.input_tokens"], wfAttrs); p.Count != 1 || p.Sum != 100 {
		t.Errorf("workflow input_tokens = %+v, want count=1 sum=100", p)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.output_tokens"], wfAttrs); p.Count != 1 || p.Sum != 25 {
		t.Errorf("workflow output_tokens = %+v, want count=1 sum=25", p)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.total_tokens"], wfAttrs); p.Count != 1 || p.Sum != 125 {
		t.Errorf("workflow total_tokens = %+v, want count=1 sum=125", p)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.inference_calls"], wfAttrs); p.Count != 1 || p.Sum != 2 {
		t.Errorf("workflow inference_calls = %+v, want count=1 sum=2", p)
	}
}

func TestExperimentalMetrics_TransferToAgent(t *testing.T) {
	reader := setupExperimentalTelemetry(t)

	sub, err := llmagent.New(llmagent.Config{
		Name:        "specialist",
		Description: "handles specialist work",
		Model: &expMetricsModel{
			responses: []*genai.Content{genai.NewContentFromText("specialist answer", genai.RoleModel)},
			usage:     []*genai.GenerateContentResponseUsageMetadata{{PromptTokenCount: 70, CandidatesTokenCount: 20}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	root, err := llmagent.New(llmagent.Config{
		Name: "coordinator",
		Model: &expMetricsModel{
			responses: []*genai.Content{
				genai.NewContentFromFunctionCall("transfer_to_agent", map[string]any{"agent_name": "specialist"}, genai.RoleModel),
			},
			usage: []*genai.GenerateContentResponseUsageMetadata{{PromptTokenCount: 50, CandidatesTokenCount: 10}},
		},
		SubAgents: []agent.Agent{sub},
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             root,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	drainRun(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText("route me", genai.RoleUser), agent.RunConfig{}))

	got := collectIntHistograms(t, reader)
	wfAttrs := map[string]string{
		"adk.experimental.root_agent.name": "coordinator",
		"gen_ai.workflow.name":             "coordinator",
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.tool_calls"], wfAttrs); p.Count != 1 || p.Sum != 1 {
		t.Errorf("workflow tool_calls = %+v, want count=1 sum=1 (transfer_to_agent)", p)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.inference_calls"], wfAttrs); p.Count != 1 || p.Sum != 2 {
		t.Errorf("workflow inference_calls = %+v, want count=1 sum=2", p)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.input_tokens"], wfAttrs); p.Count != 1 || p.Sum != 120 {
		t.Errorf("workflow input_tokens = %+v, want count=1 sum=120", p)
	}
}

func TestExperimentalMetrics_NestedWorkflowAgent(t *testing.T) {
	reader := setupExperimentalTelemetry(t)

	innerAgent, err := llmagent.New(llmagent.Config{
		Name: "inner_agent",
		Model: &expMetricsModel{
			responses: []*genai.Content{genai.NewContentFromText("inner", genai.RoleModel)},
			usage:     []*genai.GenerateContentResponseUsageMetadata{{PromptTokenCount: 30, CandidatesTokenCount: 10}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	innerNode, err := workflow.NewAgentNode(innerAgent, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	innerWf, err := workflowagent.New(workflowagent.Config{
		Name:  "inner_wf",
		Edges: workflow.Chain(workflow.Start, innerNode),
	})
	if err != nil {
		t.Fatal(err)
	}
	outerAgent, err := llmagent.New(llmagent.Config{
		Name: "outer_agent",
		Model: &expMetricsModel{
			responses: []*genai.Content{genai.NewContentFromText("outer", genai.RoleModel)},
			usage:     []*genai.GenerateContentResponseUsageMetadata{{PromptTokenCount: 50, CandidatesTokenCount: 15}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	outerNode, err := workflow.NewAgentNode(outerAgent, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	innerWfNode, err := workflow.NewAgentNode(innerWf, workflow.NodeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	outerWf, err := workflowagent.New(workflowagent.Config{
		Name:  "outer_wf",
		Edges: workflow.Chain(workflow.Start, outerNode, innerWfNode),
	})
	if err != nil {
		t.Fatal(err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             outerWf,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	drainRun(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}))

	got := collectIntHistograms(t, reader)
	outerAttrs := map[string]string{
		"adk.experimental.root_agent.name": "outer_wf",
		"gen_ai.workflow.name":             "outer_wf",
	}
	innerAttrs := map[string]string{
		"adk.experimental.root_agent.name": "outer_wf",
		"gen_ai.workflow.name":             "inner_wf",
		"gen_ai.workflow.nested":           "true",
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.input_tokens"], outerAttrs); p.Count != 1 || p.Sum != 80 {
		t.Errorf("outer input_tokens = %+v, want count=1 sum=80", p)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.input_tokens"], innerAttrs); p.Count != 1 || p.Sum != 30 {
		t.Errorf("inner input_tokens = %+v, want count=1 sum=30", p)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.inference_calls"], outerAttrs); p.Count != 1 || p.Sum != 2 {
		t.Errorf("outer inference_calls = %+v, want count=1 sum=2", p)
	}
	if p := findRunnerPoint(t, got["adk.experimental.invoke_workflow.inference_calls"], innerAttrs); p.Count != 1 || p.Sum != 1 {
		t.Errorf("inner inference_calls = %+v, want count=1 sum=1", p)
	}
}

func TestExperimentalMetrics_AgentTool(t *testing.T) {
	t.Run("wrapping LlmAgent emits no nested workflow point and rolls into outer", func(t *testing.T) {
		reader := setupExperimentalTelemetry(t)

		helper, err := llmagent.New(llmagent.Config{
			Name:        "helper",
			Description: "answers helper questions",
			Model: &expMetricsModel{
				responses: []*genai.Content{genai.NewContentFromText("helper reply", genai.RoleModel)},
				usage:     []*genai.GenerateContentResponseUsageMetadata{{PromptTokenCount: 30, CandidatesTokenCount: 10}},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		root, err := llmagent.New(llmagent.Config{
			Name: "caller",
			Model: &expMetricsModel{
				responses: []*genai.Content{
					genai.NewContentFromFunctionCall("helper", map[string]any{"request": "help"}, genai.RoleModel),
					genai.NewContentFromText("done", genai.RoleModel),
				},
				usage: []*genai.GenerateContentResponseUsageMetadata{
					{PromptTokenCount: 40, CandidatesTokenCount: 5},
					{PromptTokenCount: 50, CandidatesTokenCount: 15},
				},
			},
			Tools: []tool.Tool{agenttool.New(helper, nil)},
		})
		if err != nil {
			t.Fatal(err)
		}
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             root,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		drainRun(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}))

		got := collectIntHistograms(t, reader)
		outerAttrs := map[string]string{
			"adk.experimental.root_agent.name": "caller",
			"gen_ai.workflow.name":             "caller",
		}
		wfIn := got["adk.experimental.invoke_workflow.input_tokens"]
		if len(wfIn) != 1 {
			t.Fatalf("invoke_workflow.input_tokens = %+v, want single outer point (no nested wrapper)", wfIn)
		}
		if p := findRunnerPoint(t, wfIn, outerAttrs); p.Count != 1 || p.Sum != 120 {
			t.Errorf("outer input_tokens = %+v, want count=1 sum=120", p)
		}
		wfInf := got["adk.experimental.invoke_workflow.inference_calls"]
		if len(wfInf) != 1 {
			t.Fatalf("invoke_workflow.inference_calls = %+v, want single outer point (no nested wrapper)", wfInf)
		}
		if p := findRunnerPoint(t, wfInf, outerAttrs); p.Count != 1 || p.Sum != 3 {
			t.Errorf("outer inference_calls = %+v, want count=1 sum=3", p)
		}
		wfTools := got["adk.experimental.invoke_workflow.tool_calls"]
		if len(wfTools) != 1 {
			t.Fatalf("invoke_workflow.tool_calls = %+v, want single outer point (no nested wrapper)", wfTools)
		}
		if p := findRunnerPoint(t, wfTools, outerAttrs); p.Count != 1 || p.Sum != 1 {
			t.Errorf("outer tool_calls = %+v, want count=1 sum=1", p)
		}
		if p := findRunnerPoint(t, got["adk.experimental.invoke_agent.input_tokens"], map[string]string{"gen_ai.agent.name": "caller"}); p.Count != 1 || p.Sum != 90 {
			t.Errorf("caller input_tokens = %+v, want count=1 sum=90", p)
		}
		if p := findRunnerPoint(t, got["adk.experimental.invoke_agent.input_tokens"], map[string]string{"gen_ai.agent.name": "helper"}); p.Count != 1 || p.Sum != 30 {
			t.Errorf("helper input_tokens = %+v, want count=1 sum=30", p)
		}
	})

	t.Run("wrapping WorkflowAgent emits nested workflow point and rolls into outer", func(t *testing.T) {
		reader := setupExperimentalTelemetry(t)

		leaf, err := llmagent.New(llmagent.Config{
			Name: "leaf",
			Model: &expMetricsModel{
				responses: []*genai.Content{genai.NewContentFromText("leaf reply", genai.RoleModel)},
				usage:     []*genai.GenerateContentResponseUsageMetadata{{PromptTokenCount: 30, CandidatesTokenCount: 10}},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		leafNode, err := workflow.NewAgentNode(leaf, workflow.NodeConfig{})
		if err != nil {
			t.Fatal(err)
		}
		subWf, err := workflowagent.New(workflowagent.Config{
			Name:        "sub_wf",
			Description: "runs sub workflow",
			Edges:       workflow.Chain(workflow.Start, leafNode),
		})
		if err != nil {
			t.Fatal(err)
		}
		root, err := llmagent.New(llmagent.Config{
			Name: "caller",
			Model: &expMetricsModel{
				responses: []*genai.Content{
					genai.NewContentFromFunctionCall("sub_wf", map[string]any{"request": "run"}, genai.RoleModel),
					genai.NewContentFromText("done", genai.RoleModel),
				},
				usage: []*genai.GenerateContentResponseUsageMetadata{
					{PromptTokenCount: 40, CandidatesTokenCount: 5},
					{PromptTokenCount: 50, CandidatesTokenCount: 15},
				},
			},
			Tools: []tool.Tool{agenttool.New(subWf, nil)},
		})
		if err != nil {
			t.Fatal(err)
		}
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             root,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		drainRun(t, r.Run(t.Context(), "u", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}))

		got := collectIntHistograms(t, reader)
		outerAttrs := map[string]string{
			"adk.experimental.root_agent.name": "caller",
			"gen_ai.workflow.name":             "caller",
		}
		nestedAttrs := map[string]string{
			"adk.experimental.root_agent.name": "caller",
			"gen_ai.workflow.name":             "sub_wf",
			"gen_ai.workflow.nested":           "true",
		}
		wfIn := got["adk.experimental.invoke_workflow.input_tokens"]
		if len(wfIn) != 2 {
			t.Fatalf("invoke_workflow.input_tokens = %+v, want 2 points (caller + sub_wf)", wfIn)
		}
		if p := findRunnerPoint(t, wfIn, outerAttrs); p.Count != 1 || p.Sum != 120 {
			t.Errorf("outer input_tokens = %+v, want count=1 sum=120", p)
		}
		if p := findRunnerPoint(t, wfIn, nestedAttrs); p.Count != 1 || p.Sum != 30 {
			t.Errorf("nested sub_wf input_tokens = %+v, want count=1 sum=30", p)
		}
		wfInf := got["adk.experimental.invoke_workflow.inference_calls"]
		if len(wfInf) != 2 {
			t.Fatalf("invoke_workflow.inference_calls = %+v, want 2 points (caller + sub_wf)", wfInf)
		}
		if p := findRunnerPoint(t, wfInf, outerAttrs); p.Count != 1 || p.Sum != 3 {
			t.Errorf("outer inference_calls = %+v, want count=1 sum=3", p)
		}
		if p := findRunnerPoint(t, wfInf, nestedAttrs); p.Count != 1 || p.Sum != 1 {
			t.Errorf("nested sub_wf inference_calls = %+v, want count=1 sum=1", p)
		}
		wfTools := got["adk.experimental.invoke_workflow.tool_calls"]
		if len(wfTools) != 2 {
			t.Fatalf("invoke_workflow.tool_calls = %+v, want 2 points (caller + sub_wf)", wfTools)
		}
		if p := findRunnerPoint(t, wfTools, outerAttrs); p.Count != 1 || p.Sum != 1 {
			t.Errorf("outer tool_calls = %+v, want count=1 sum=1", p)
		}
		if p := findRunnerPoint(t, wfTools, nestedAttrs); p.Count != 1 || p.Sum != 0 {
			t.Errorf("nested sub_wf tool_calls = %+v, want count=1 sum=0", p)
		}
	})
}
