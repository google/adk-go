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
	"context"
	"errors"
	"fmt"
	"iter"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
	"google.golang.org/adk/v2/tool/functiontool"
)

type compactionTestModel struct {
	name string

	mu          sync.Mutex
	responses   []*model.LLMResponse
	reqs        []*model.LLMRequest
	hasDeadline []bool
	onCall      func(idx int, req *model.LLMRequest)
}

func (m *compactionTestModel) Name() string {
	if m.name != "" {
		return m.name
	}
	return "compaction-test-model"
}

func (m *compactionTestModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *compactionTestModel) GenerateContent(ctx context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	_, hasDeadline := ctx.Deadline()
	return func(yield func(*model.LLMResponse, error) bool) {
		m.mu.Lock()
		idx := len(m.reqs)
		m.reqs = append(m.reqs, req)
		m.hasDeadline = append(m.hasDeadline, hasDeadline)
		if idx >= len(m.responses) {
			m.mu.Unlock()
			yield(nil, fmt.Errorf("%s: unexpected request %d (only %d scripted responses)", m.Name(), idx, len(m.responses)))
			return
		}
		resp := m.responses[idx]
		cb := m.onCall
		m.mu.Unlock()
		if cb != nil {
			cb(idx, req)
		}
		yield(resp, nil)
	}
}

func (m *compactionTestModel) requestCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.reqs)
}

func (m *compactionTestModel) requestAt(i int) *model.LLMRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.reqs[i]
}

func (m *compactionTestModel) deadlineAt(i int) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.hasDeadline[i]
}

// concurrentCompactionModel answers requests based on the conversation contents
// so concurrent invocations sharing one runner and agenttool stay isolated.
type concurrentCompactionModel struct {
	name string
	mu   sync.Mutex
	reqs []*model.LLMRequest
	fn   func(req *model.LLMRequest) *model.LLMResponse
}

func (m *concurrentCompactionModel) Name() string                     { return m.name }
func (m *concurrentCompactionModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *concurrentCompactionModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.mu.Lock()
		m.reqs = append(m.reqs, req)
		m.mu.Unlock()
		yield(m.fn(req), nil)
	}
}

func (m *concurrentCompactionModel) requestCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.reqs)
}

type countingSummarizer struct {
	summary string
	mu      sync.Mutex
	calls   int
}

func (s *countingSummarizer) SummarizeEvents(_ context.Context, _ []*session.Event) (compaction.SummarizeResult, error) {
	s.mu.Lock()
	s.calls++
	s.mu.Unlock()
	return compaction.SummarizeResult{
		Content: genai.NewContentFromText(s.summary, genai.RoleModel),
	}, nil
}

func (s *countingSummarizer) Calls() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls
}

func textReply(text string, promptTokens int32) *model.LLMResponse {
	resp := &model.LLMResponse{
		Content:      genai.NewContentFromText(text, genai.RoleModel),
		TurnComplete: true,
	}
	if promptTokens > 0 {
		resp.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount: promptTokens,
		}
	}
	return resp
}

func callReply(name string, args map[string]any, promptTokens int32) *model.LLMResponse {
	resp := &model.LLMResponse{
		Content: &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{
				genai.NewPartFromFunctionCall(name, args),
			},
		},
		TurnComplete: true,
	}
	if promptTokens > 0 {
		resp.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount: promptTokens,
		}
	}
	return resp
}

func requestContainsText(req *model.LLMRequest, sub string) bool {
	if req == nil {
		return false
	}
	for _, c := range req.Contents {
		if c == nil {
			continue
		}
		for _, p := range c.Parts {
			if p == nil {
				continue
			}
			if strings.Contains(p.Text, sub) {
				return true
			}
			if p.FunctionResponse != nil {
				if strings.Contains(fmt.Sprint(p.FunctionResponse.Response), sub) {
					return true
				}
			}
		}
	}
	return false
}

func countFunctionResponses(req *model.LLMRequest) int {
	if req == nil {
		return 0
	}
	n := 0
	for _, c := range req.Contents {
		if c == nil {
			continue
		}
		for _, p := range c.Parts {
			if p != nil && p.FunctionResponse != nil {
				n++
			}
		}
	}
	return n
}

func readFileTool(t *testing.T, body string) tool.Tool {
	t.Helper()
	type args struct{}
	type result struct {
		Body string `json:"body"`
	}
	ft, err := functiontool.New(functiontool.Config{
		Name:        "read_file",
		Description: "Reads a file.",
	}, func(_ agent.Context, _ args) (result, error) {
		return result{Body: body}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(read_file) error = %v", err)
	}
	return ft
}

func runAndFinalText(t *testing.T, ctx context.Context, r *runner.Runner, userID, sessionID, text string) (string, error) {
	t.Helper()
	var finalText string
	for ev, err := range r.Run(ctx, userID, sessionID, genai.NewContentFromText(text, genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			return finalText, err
		}
		if ev != nil && ev.Content != nil {
			for _, p := range ev.Content.Parts {
				if p != nil && p.Text != "" {
					finalText = p.Text
				}
			}
		}
	}
	return finalText, nil
}

func compactionEventSummaries(t *testing.T, svc session.Service, appName, userID, sessionID string) []string {
	t.Helper()
	got, err := svc.Get(t.Context(), &session.GetRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatalf("session.Get() error = %v", err)
	}
	var out []string
	for ev := range got.Session.Events().All() {
		if ev != nil && ev.Actions.Compaction != nil && ev.Actions.Compaction.CompactedContent != nil {
			var sb strings.Builder
			for _, p := range ev.Actions.Compaction.CompactedContent.Parts {
				if p != nil {
					sb.WriteString(p.Text)
				}
			}
			out = append(out, sb.String())
		}
	}
	return out
}

func TestAgentTool_CompactionDisabledWithoutTokenThreshold(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name               string
		buildCompaction    func(sum *countingSummarizer) *compaction.Config
		wantSummarizerCall int
		wantCallerSummary  int
	}{
		{
			name:               "nil_compaction",
			buildCompaction:    func(*countingSummarizer) *compaction.Config { return nil },
			wantSummarizerCall: 0,
			wantCallerSummary:  0,
		},
		{
			name: "sliding_window_only",
			buildCompaction: func(sum *countingSummarizer) *compaction.Config {
				return &compaction.Config{
					CompactionInterval: 1,
					OverlapSize:        0,
					Summarizer:         sum,
				}
			},
			wantSummarizerCall: 1,
			wantCallerSummary:  1,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			sum := &countingSummarizer{summary: "SUMMARY"}
			toolModel := &compactionTestModel{
				name: "tool_model",
				responses: []*model.LLMResponse{
					callReply("read_file", map[string]any{}, 200),
					callReply("read_file", map[string]any{}, 200),
					callReply("read_file", map[string]any{}, 200),
					textReply("nested answer", 200),
				},
			}
			toolAgent, err := llmagent.New(llmagent.Config{
				Name:  "tool_agent",
				Model: toolModel,
				Tools: []tool.Tool{readFileTool(t, "file contents")},
			})
			if err != nil {
				t.Fatalf("llmagent.New(tool_agent) error = %v", err)
			}
			rootModel := &compactionTestModel{
				name: "root_model",
				responses: []*model.LLMResponse{
					callReply("tool_agent", map[string]any{"request": "read files"}, 10),
					textReply("root answer", 10),
				},
			}
			rootAgent, err := llmagent.New(llmagent.Config{
				Name:  "root_agent",
				Model: rootModel,
				Tools: []tool.Tool{agenttool.New(toolAgent, nil)},
			})
			if err != nil {
				t.Fatalf("llmagent.New(root_agent) error = %v", err)
			}

			svc := session.InMemoryService()
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             rootAgent,
				SessionService:    svc,
				AutoCreateSession: true,
				Compaction:        tc.buildCompaction(sum),
			})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}

			gotText, err := runAndFinalText(t, t.Context(), r, "u", "s", "go")
			if err != nil {
				t.Fatalf("r.Run() error = %v", err)
			}
			if gotText != "root answer" {
				t.Errorf("final text = %q, want %q", gotText, "root answer")
			}
			if got := toolModel.requestCount(); got != 4 {
				t.Fatalf("toolModel requests = %d, want 4", got)
			}
			req3 := toolModel.requestAt(3)
			if got := countFunctionResponses(req3); got != 3 {
				t.Errorf("toolModel request[3] FunctionResponse count = %d, want 3", got)
			}
			if requestContainsText(req3, "SUMMARY") {
				t.Error("toolModel request[3] unexpectedly contained SUMMARY")
			}
			if got := sum.Calls(); got != tc.wantSummarizerCall {
				t.Errorf("summarizer.Calls() = %d, want %d", got, tc.wantSummarizerCall)
			}
			summaries := compactionEventSummaries(t, svc, "app", "u", "s")
			if len(summaries) != tc.wantCallerSummary {
				t.Fatalf("caller compaction events = %d, want %d", len(summaries), tc.wantCallerSummary)
			}
			if tc.wantCallerSummary == 1 && !strings.Contains(summaries[0], "SUMMARY") {
				t.Errorf("caller compaction summary = %q, want to contain SUMMARY", summaries[0])
			}
		})
	}
}

func TestAgentTool_CompactionTriggersOnEstimatedTokensWithoutUsageMetadata(t *testing.T) {
	t.Parallel()

	sum := &countingSummarizer{summary: "ESTIMATED SUMMARY"}
	firstPayload := "FIRST_LARGE_PAYLOAD_" + strings.Repeat("a", 300)
	secondPayload := "SECOND_LARGE_PAYLOAD_" + strings.Repeat("b", 300)
	var fileCalls atomic.Int32
	type args struct{}
	type result struct {
		Body string `json:"body"`
	}
	readTool, err := functiontool.New(functiontool.Config{
		Name:        "read_file",
		Description: "Reads a large chunk.",
	}, func(_ agent.Context, _ args) (result, error) {
		switch fileCalls.Add(1) {
		case 1:
			return result{Body: firstPayload}, nil
		default:
			return result{Body: secondPayload}, nil
		}
	})
	if err != nil {
		t.Fatalf("functiontool.New(read_file) error = %v", err)
	}

	toolModel := &compactionTestModel{
		name: "tool_model",
		responses: []*model.LLMResponse{
			callReply("read_file", map[string]any{}, 0),
			callReply("read_file", map[string]any{}, 0),
			callReply("read_file", map[string]any{}, 0),
			textReply("nested answer", 0),
		},
	}
	toolAgent, err := llmagent.New(llmagent.Config{
		Name:  "tool_agent",
		Model: toolModel,
		Tools: []tool.Tool{readTool},
	})
	if err != nil {
		t.Fatalf("llmagent.New(tool_agent) error = %v", err)
	}
	rootModel := &compactionTestModel{
		name: "root_model",
		responses: []*model.LLMResponse{
			callReply("tool_agent", map[string]any{"request": "read chunks"}, 10),
			textReply("root answer", 10),
		},
	}
	rootAgent, err := llmagent.New(llmagent.Config{
		Name:  "root_agent",
		Model: rootModel,
		Tools: []tool.Tool{agenttool.New(toolAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(root_agent) error = %v", err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             rootAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		Compaction: &compaction.Config{
			TokenThreshold:     100,
			EventRetentionSize: 1,
			Summarizer:         sum,
		},
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	gotText, err := runAndFinalText(t, t.Context(), r, "u", "s", "go")
	if err != nil {
		t.Fatalf("r.Run() error = %v", err)
	}
	if gotText != "root answer" {
		t.Errorf("final text = %q, want %q", gotText, "root answer")
	}
	if got := toolModel.requestCount(); got != 4 {
		t.Fatalf("toolModel requests = %d, want 4", got)
	}
	req3 := toolModel.requestAt(3)
	if !requestContainsText(req3, "ESTIMATED SUMMARY") {
		t.Error("toolModel request[3] missing ESTIMATED SUMMARY")
	}
	if requestContainsText(req3, "FIRST_LARGE_PAYLOAD_") {
		t.Error("toolModel request[3] still contains earliest large payload")
	}
	if got := sum.Calls(); got != 1 {
		t.Errorf("summarizer.Calls() = %d, want 1", got)
	}
}

func TestAgentTool_CompactionSkipsPostInvocationOnEmptyNestedRun(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name  string
		wrap  func(t *testing.T, inner agent.Agent) agent.Agent
		tName string
	}{
		{
			name:  "llm_agent",
			wrap:  func(_ *testing.T, inner agent.Agent) agent.Agent { return inner },
			tName: "tool_agent",
		},
		{
			name: "sequential_agent",
			wrap: func(t *testing.T, inner agent.Agent) agent.Agent {
				t.Helper()
				seq, err := sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{Name: "seq_agent", SubAgents: []agent.Agent{inner}},
				})
				if err != nil {
					t.Fatalf("sequentialagent.New() error = %v", err)
				}
				return seq
			},
			tName: "seq_agent",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			toolModel := &compactionTestModel{
				name:      "tool_model",
				responses: []*model.LLMResponse{textReply("unreachable", 200)},
			}
			inner, err := llmagent.New(llmagent.Config{
				Name:  "tool_agent",
				Model: toolModel,
				BeforeAgentCallbacks: []agent.BeforeAgentCallback{
					func(agent.Context) (*genai.Content, error) {
						return &genai.Content{}, nil
					},
				},
			})
			if err != nil {
				t.Fatalf("llmagent.New(tool_agent) error = %v", err)
			}
			wrapped := tc.wrap(t, inner)

			rootModel := &compactionTestModel{
				name: "root_model",
				responses: []*model.LLMResponse{
					callReply(tc.tName, map[string]any{"request": strings.Repeat("long nested input ", 40)}, 200),
					textReply("root answer", 10),
					textReply("CALLER SUMMARY", 10),
				},
			}
			rootAgent, err := llmagent.New(llmagent.Config{
				Name:  "root_agent",
				Model: rootModel,
				Tools: []tool.Tool{agenttool.New(wrapped, nil)},
			})
			if err != nil {
				t.Fatalf("llmagent.New(root_agent) error = %v", err)
			}

			svc := session.InMemoryService()
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             rootAgent,
				SessionService:    svc,
				AutoCreateSession: true,
				Compaction: &compaction.Config{
					CompactionInterval: 1,
					TokenThreshold:     100,
					EventRetentionSize: 1,
				},
			})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}

			gotText, err := runAndFinalText(t, t.Context(), r, "u", "s", "go")
			if err != nil {
				t.Fatalf("r.Run() error = %v", err)
			}
			if gotText != "root answer" {
				t.Errorf("final text = %q, want %q", gotText, "root answer")
			}
			if got := toolModel.requestCount(); got != 0 {
				t.Errorf("toolModel requests = %d, want 0", got)
			}
			if got := rootModel.requestCount(); got != 3 {
				t.Errorf("rootModel requests = %d, want 3", got)
			}
			summaries := compactionEventSummaries(t, svc, "app", "u", "s")
			if len(summaries) != 1 || !strings.Contains(summaries[0], "CALLER SUMMARY") {
				t.Errorf("caller compaction summaries = %v, want 1 containing CALLER SUMMARY", summaries)
			}
		})
	}
}

func TestAgentTool_CompactionCompositeWrappedAgentUsesInnerModelLazily(t *testing.T) {
	t.Parallel()

	temp := float32(0.25)
	toolModel := &compactionTestModel{
		name: "tool_model",
		responses: []*model.LLMResponse{
			callReply("read_file", map[string]any{}, 10),
			callReply("read_file", map[string]any{}, 200),
			textReply("INNER DEFAULT SUMMARY", 10),
			textReply("nested answer", 200),
		},
	}
	innerAgent, err := llmagent.New(llmagent.Config{
		Name:  "inner_agent",
		Model: toolModel,
		Tools: []tool.Tool{readFileTool(t, "file contents")},
		GenerateContentConfig: &genai.GenerateContentConfig{
			Temperature: &temp,
			Labels:      map[string]string{"lane": "inner"},
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New(inner_agent) error = %v", err)
	}
	seqAgent, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "seq_agent",
			SubAgents: []agent.Agent{innerAgent},
		},
	})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}
	rootModel := &compactionTestModel{
		name: "root_model",
		responses: []*model.LLMResponse{
			callReply("seq_agent", map[string]any{"request": "inspect"}, 10),
			textReply("root answer", 10),
		},
	}
	rootAgent, err := llmagent.New(llmagent.Config{
		Name:  "root_agent",
		Model: rootModel,
		Tools: []tool.Tool{agenttool.New(seqAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(root_agent) error = %v", err)
	}

	callerCfg := &compaction.Config{
		TokenThreshold:     100,
		EventRetentionSize: 1,
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             rootAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		Compaction:        callerCfg,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	// Run on a context with no deadline so only the default summarizer timeout
	// attaches a deadline.
	runCtx := t.Context()
	if _, hasDeadline := runCtx.Deadline(); hasDeadline {
		t.Fatal("t.Context() unexpectedly carried a deadline")
	}

	gotText, err := runAndFinalText(t, runCtx, r, "u", "s", "go")
	if err != nil {
		t.Fatalf("r.Run() error = %v", err)
	}
	if gotText != "root answer" {
		t.Errorf("final text = %q, want %q", gotText, "root answer")
	}
	if got := toolModel.requestCount(); got != 4 {
		t.Fatalf("toolModel requests = %d, want 4", got)
	}
	if got := rootModel.requestCount(); got != 2 {
		t.Fatalf("rootModel requests = %d, want 2", got)
	}
	sumReq := toolModel.requestAt(2)
	if sumReq.Config == nil || sumReq.Config.Temperature == nil || *sumReq.Config.Temperature != 0.25 {
		t.Errorf("summarization request Temperature = %+v, want 0.25", sumReq.Config)
	}
	if sumReq.Config == nil || sumReq.Config.Labels["lane"] != "inner" {
		t.Errorf("summarization request Labels = %+v, want lane=inner", sumReq.Config)
	}
	if !toolModel.deadlineAt(2) {
		t.Error("summarization call (toolModel[2]) had no context deadline, want default summarizer deadline")
	}
	for _, idx := range []int{0, 1, 3} {
		if toolModel.deadlineAt(idx) {
			t.Errorf("ordinary toolModel[%d] call unexpectedly had a context deadline", idx)
		}
	}
	for _, idx := range []int{0, 1} {
		if rootModel.deadlineAt(idx) {
			t.Errorf("ordinary rootModel[%d] call unexpectedly had a context deadline", idx)
		}
	}
	if !requestContainsText(toolModel.requestAt(3), "INNER DEFAULT SUMMARY") {
		t.Error("toolModel request[3] missing INNER DEFAULT SUMMARY")
	}
	if callerCfg.Summarizer != nil {
		t.Errorf("callerCfg.Summarizer was mutated to %v, want nil", callerCfg.Summarizer)
	}
}

func TestAgentTool_CompactionCompositeMultiSubAgentUsesEachExecutingModel(t *testing.T) {
	t.Parallel()

	var subBStarted atomic.Bool
	var modelACalledAfterSubB atomic.Bool

	modelA := &compactionTestModel{
		name: "model_a",
		responses: []*model.LLMResponse{
			callReply("read_file", map[string]any{}, 10),
			callReply("read_file", map[string]any{}, 200),
			textReply("SUMMARY A", 10),
			textReply("answer A", 10),
		},
		onCall: func(_ int, _ *model.LLMRequest) {
			if subBStarted.Load() {
				modelACalledAfterSubB.Store(true)
			}
		},
	}
	modelB := &compactionTestModel{
		name: "model_b",
		responses: []*model.LLMResponse{
			callReply("read_file", map[string]any{}, 10),
			callReply("read_file", map[string]any{}, 200),
			textReply("SUMMARY B", 10),
			textReply("answer B", 10),
		},
	}
	subA, err := llmagent.New(llmagent.Config{
		Name:  "sub_a",
		Model: modelA,
		Tools: []tool.Tool{readFileTool(t, "file A")},
	})
	if err != nil {
		t.Fatalf("llmagent.New(sub_a) error = %v", err)
	}
	subB, err := llmagent.New(llmagent.Config{
		Name:  "sub_b",
		Model: modelB,
		Tools: []tool.Tool{readFileTool(t, "file B")},
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(agent.Context) (*genai.Content, error) {
				subBStarted.Store(true)
				return nil, nil
			},
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New(sub_b) error = %v", err)
	}
	seqAgent, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "seq_multi",
			SubAgents: []agent.Agent{subA, subB},
		},
	})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}
	rootModel := &compactionTestModel{
		name: "root_model",
		responses: []*model.LLMResponse{
			callReply("seq_multi", map[string]any{"request": "run both"}, 10),
			textReply("root answer", 10),
		},
	}
	rootAgent, err := llmagent.New(llmagent.Config{
		Name:  "root_agent",
		Model: rootModel,
		Tools: []tool.Tool{agenttool.New(seqAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(root_agent) error = %v", err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             rootAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		Compaction: &compaction.Config{
			TokenThreshold:     100,
			EventRetentionSize: 1,
		},
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	gotText, err := runAndFinalText(t, t.Context(), r, "u", "s", "go")
	if err != nil {
		t.Fatalf("r.Run() error = %v", err)
	}
	if gotText != "root answer" {
		t.Errorf("final text = %q, want %q", gotText, "root answer")
	}
	if got := modelA.requestCount(); got != 4 {
		t.Fatalf("modelA requests = %d, want 4", got)
	}
	if got := modelB.requestCount(); got != 4 {
		t.Fatalf("modelB requests = %d, want 4", got)
	}
	if modelACalledAfterSubB.Load() {
		t.Error("modelA was called after sub_b started; sub_a's summarizer leaked onto sub_b")
	}
	if !requestContainsText(modelA.requestAt(3), "SUMMARY A") {
		t.Error("modelA request[3] missing SUMMARY A")
	}
	if !requestContainsText(modelB.requestAt(3), "SUMMARY B") {
		t.Error("modelB request[3] missing SUMMARY B")
	}
}

func TestAgentTool_CompactionNestedCancellationStopsSummarizer(t *testing.T) {
	t.Parallel()

	runCtx, cancel := context.WithCancel(t.Context())
	defer cancel()

	sum := &countingSummarizer{summary: "SHOULD NOT RUN"}
	var calls atomic.Int32
	type args struct{}
	type result struct {
		Body string `json:"body"`
	}
	cancelingTool, err := functiontool.New(functiontool.Config{
		Name:        "read_file",
		Description: "Cancels caller context on second call.",
	}, func(_ agent.Context, _ args) (result, error) {
		if calls.Add(1) == 2 {
			cancel()
		}
		return result{Body: "file contents"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(read_file) error = %v", err)
	}

	toolModel := &compactionTestModel{
		name: "tool_model",
		responses: []*model.LLMResponse{
			callReply("read_file", map[string]any{}, 10),
			callReply("read_file", map[string]any{}, 200),
			textReply("unreachable", 10),
		},
	}
	toolAgent, err := llmagent.New(llmagent.Config{
		Name:  "tool_agent",
		Model: toolModel,
		Tools: []tool.Tool{cancelingTool},
	})
	if err != nil {
		t.Fatalf("llmagent.New(tool_agent) error = %v", err)
	}
	rootModel := &compactionTestModel{
		name: "root_model",
		responses: []*model.LLMResponse{
			callReply("tool_agent", map[string]any{"request": "inspect"}, 10),
			textReply("root answer", 10),
		},
	}
	rootAgent, err := llmagent.New(llmagent.Config{
		Name:  "root_agent",
		Model: rootModel,
		Tools: []tool.Tool{agenttool.New(toolAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(root_agent) error = %v", err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             rootAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		Compaction: &compaction.Config{
			TokenThreshold:     100,
			EventRetentionSize: 1,
			Summarizer:         sum,
		},
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	_, err = runAndFinalText(t, runCtx, r, "u", "s", "go")
	if !errors.Is(err, context.Canceled) {
		t.Errorf("r.Run() error = %v, want context.Canceled", err)
	}
	if got := sum.Calls(); got != 0 {
		t.Errorf("summarizer.Calls() = %d, want 0 after cancellation", got)
	}
}

func TestAgentTool_CompactionConcurrentNestedRunsIsolated(t *testing.T) {
	t.Parallel()

	toolModel := &concurrentCompactionModel{
		name: "concurrent_tool_model",
		fn: func(req *model.LLMRequest) *model.LLMResponse {
			// Summarizer prompts contain the conversation history transcript marker
			// and have no declared tools.
			if req.Config == nil || len(req.Config.Tools) == 0 {
				return textReply("CONCURRENT NESTED SUMMARY", 10)
			}
			if requestContainsText(req, "CONCURRENT NESTED SUMMARY") {
				return textReply("nested answer", 10)
			}
			switch countFunctionResponses(req) {
			case 0:
				return callReply("read_file", map[string]any{}, 10)
			case 1:
				return callReply("read_file", map[string]any{}, 200)
			default:
				return textReply("uncompacted answer", 10)
			}
		},
	}
	toolAgent, err := llmagent.New(llmagent.Config{
		Name:  "tool_agent",
		Model: toolModel,
		Tools: []tool.Tool{readFileTool(t, "file contents")},
	})
	if err != nil {
		t.Fatalf("llmagent.New(tool_agent) error = %v", err)
	}
	rootModel := &concurrentCompactionModel{
		name: "concurrent_root_model",
		fn: func(req *model.LLMRequest) *model.LLMResponse {
			if countFunctionResponses(req) == 0 {
				return callReply("tool_agent", map[string]any{"request": "inspect"}, 10)
			}
			return textReply("root answer", 10)
		},
	}
	rootAgent, err := llmagent.New(llmagent.Config{
		Name:  "root_agent",
		Model: rootModel,
		Tools: []tool.Tool{agenttool.New(toolAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(root_agent) error = %v", err)
	}

	callerCfg := &compaction.Config{
		TokenThreshold:     100,
		EventRetentionSize: 1,
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             rootAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		Compaction:        callerCfg,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	const workers = 8
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for i := range workers {
		wg.Go(func() {
			gotText, err := runAndFinalText(t, t.Context(), r, "u", fmt.Sprintf("s-%d", i), fmt.Sprintf("go-%d", i))
			if err != nil {
				errs <- fmt.Errorf("worker %d error: %w", i, err)
				return
			}
			if gotText != "root answer" {
				errs <- fmt.Errorf("worker %d text = %q, want %q", i, gotText, "root answer")
			}
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if got := toolModel.requestCount(); got != workers*4 {
		t.Errorf("toolModel requests = %d, want %d", got, workers*4)
	}
	if got := rootModel.requestCount(); got != workers*2 {
		t.Errorf("rootModel requests = %d, want %d", got, workers*2)
	}
	if callerCfg.Summarizer != nil {
		t.Errorf("callerCfg.Summarizer was mutated to %v, want nil", callerCfg.Summarizer)
	}
}

func TestAgentTool_CompactionNestedDefaultSummarizerUsesWrappedModelAfterCallerCompacted(t *testing.T) {
	t.Parallel()

	toolModel := &compactionTestModel{
		name: "tool_model",
		responses: []*model.LLMResponse{
			callReply("read_file", map[string]any{}, 10),
			callReply("read_file", map[string]any{}, 200),
			textReply("NESTED SUMMARY", 10),
			textReply("nested answer", 10),
		},
	}
	toolAgent, err := llmagent.New(llmagent.Config{
		Name:  "tool_agent",
		Model: toolModel,
		Tools: []tool.Tool{readFileTool(t, "file contents")},
	})
	if err != nil {
		t.Fatalf("llmagent.New(tool_agent) error = %v", err)
	}
	rootModel := &compactionTestModel{
		name: "root_model",
		responses: []*model.LLMResponse{
			textReply("Earlier answer", 200),
			textReply("CALLER SUMMARY", 10),
			callReply("tool_agent", map[string]any{"request": "inspect"}, 10),
			textReply("root answer", 10),
		},
	}
	rootAgent, err := llmagent.New(llmagent.Config{
		Name:  "root_agent",
		Model: rootModel,
		Tools: []tool.Tool{agenttool.New(toolAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(root_agent) error = %v", err)
	}

	callerCfg := &compaction.Config{
		TokenThreshold:     100,
		EventRetentionSize: 1,
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             rootAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		Compaction:        callerCfg,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	// Turn 1 reports 200 prompt tokens on the caller so turn 2 compacts on the
	// caller first before invoking tool_agent.
	turn1, err := runAndFinalText(t, t.Context(), r, "u", "s", "Earlier question")
	if err != nil {
		t.Fatalf("turn 1 error = %v", err)
	}
	if turn1 != "Earlier answer" {
		t.Errorf("turn 1 text = %q, want %q", turn1, "Earlier answer")
	}

	turn2, err := runAndFinalText(t, t.Context(), r, "u", "s", "Start the task")
	if err != nil {
		t.Fatalf("turn 2 error = %v", err)
	}
	if turn2 != "root answer" {
		t.Errorf("turn 2 text = %q, want %q", turn2, "root answer")
	}
	if got := rootModel.requestCount(); got != 4 {
		t.Errorf("rootModel requests = %d, want 4", got)
	}
	if got := toolModel.requestCount(); got != 4 {
		t.Fatalf("toolModel requests = %d, want 4", got)
	}
	if !requestContainsText(toolModel.requestAt(3), "NESTED SUMMARY") {
		t.Error("toolModel request[3] missing NESTED SUMMARY")
	}
	if callerCfg.Summarizer != nil {
		t.Errorf("callerCfg.Summarizer was mutated to %v, want nil", callerCfg.Summarizer)
	}
}

func TestAgentTool_CompactionSingleHopMarkDoesNotLeakToIndependentRunner(t *testing.T) {
	t.Parallel()

	outerSum := &countingSummarizer{summary: "OUTER SUMMARY"}
	innerSum := &countingSummarizer{summary: "INDEPENDENT SUMMARY"}

	type args struct{}
	type result struct {
		Answer string `json:"answer"`
	}
	independentRunnerTool, err := functiontool.New(functiontool.Config{
		Name:        "run_independent",
		Description: "Starts an independent runner.",
	}, func(ctx agent.Context, _ args) (result, error) {
		indModel := &compactionTestModel{
			name:      "ind_model",
			responses: []*model.LLMResponse{textReply("independent answer", 10)},
		}
		indAgent, err := llmagent.New(llmagent.Config{
			Name:  "ind_agent",
			Model: indModel,
		})
		if err != nil {
			return result{}, err
		}
		indRunner, err := runner.New(runner.Config{
			AppName:           "ind_app",
			Agent:             indAgent,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
			Compaction: &compaction.Config{
				CompactionInterval: 1,
				Summarizer:         innerSum,
			},
		})
		if err != nil {
			return result{}, err
		}
		ans, err := runAndFinalText(t, ctx, indRunner, "u-ind", "s-ind", "hello independent")
		return result{Answer: ans}, err
	})
	if err != nil {
		t.Fatalf("functiontool.New(run_independent) error = %v", err)
	}

	toolModel := &compactionTestModel{
		name: "tool_model",
		responses: []*model.LLMResponse{
			callReply("run_independent", map[string]any{}, 10),
			textReply("nested answer", 10),
		},
	}
	toolAgent, err := llmagent.New(llmagent.Config{
		Name:  "tool_agent",
		Model: toolModel,
		Tools: []tool.Tool{independentRunnerTool},
	})
	if err != nil {
		t.Fatalf("llmagent.New(tool_agent) error = %v", err)
	}
	rootModel := &compactionTestModel{
		name: "root_model",
		responses: []*model.LLMResponse{
			callReply("tool_agent", map[string]any{"request": "delegate"}, 10),
			textReply("root answer", 10),
		},
	}
	rootAgent, err := llmagent.New(llmagent.Config{
		Name:  "root_agent",
		Model: rootModel,
		Tools: []tool.Tool{agenttool.New(toolAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(root_agent) error = %v", err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             rootAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		Compaction: &compaction.Config{
			TokenThreshold:     100,
			EventRetentionSize: 1,
			Summarizer:         outerSum,
		},
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	gotText, err := runAndFinalText(t, t.Context(), r, "u", "s", "go")
	if err != nil {
		t.Fatalf("r.Run() error = %v", err)
	}
	if gotText != "root answer" {
		t.Errorf("final text = %q, want %q", gotText, "root answer")
	}
	if got := innerSum.Calls(); got != 1 {
		t.Errorf("innerSum.Calls() = %d, want 1 (single-hop mark leaked into independent runner)", got)
	}
	if got := outerSum.Calls(); got != 0 {
		t.Errorf("outerSum.Calls() = %d, want 0", got)
	}
}

func TestAgentTool_CompactionTwoLevelNestedAgentToolIsolatesDefaultSummarizers(t *testing.T) {
	t.Parallel()

	leafModel := &compactionTestModel{
		name: "leaf_model",
		responses: []*model.LLMResponse{
			callReply("read_file", map[string]any{}, 10),
			callReply("read_file", map[string]any{}, 200),
			textReply("LEAF SUMMARY", 10),
			textReply("leaf answer", 10),
		},
	}
	leafAgent, err := llmagent.New(llmagent.Config{
		Name:  "leaf_agent",
		Model: leafModel,
		Tools: []tool.Tool{readFileTool(t, "leaf file")},
	})
	if err != nil {
		t.Fatalf("llmagent.New(leaf_agent) error = %v", err)
	}
	midModel := &compactionTestModel{
		name: "mid_model",
		responses: []*model.LLMResponse{
			callReply("leaf_agent", map[string]any{"request": "read leaf"}, 10),
			textReply("mid answer", 10),
		},
	}
	midAgent, err := llmagent.New(llmagent.Config{
		Name:  "mid_agent",
		Model: midModel,
		Tools: []tool.Tool{agenttool.New(leafAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(mid_agent) error = %v", err)
	}
	rootModel := &compactionTestModel{
		name: "root_model",
		responses: []*model.LLMResponse{
			callReply("mid_agent", map[string]any{"request": "ask mid"}, 10),
			textReply("root answer", 10),
		},
	}
	rootAgent, err := llmagent.New(llmagent.Config{
		Name:  "root_agent",
		Model: rootModel,
		Tools: []tool.Tool{agenttool.New(midAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(root_agent) error = %v", err)
	}

	callerCfg := &compaction.Config{
		TokenThreshold:     100,
		EventRetentionSize: 1,
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             rootAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		Compaction:        callerCfg,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	gotText, err := runAndFinalText(t, t.Context(), r, "u", "s", "go")
	if err != nil {
		t.Fatalf("r.Run() error = %v", err)
	}
	if gotText != "root answer" {
		t.Errorf("final text = %q, want %q", gotText, "root answer")
	}
	if got := leafModel.requestCount(); got != 4 {
		t.Fatalf("leafModel requests = %d, want 4", got)
	}
	if !requestContainsText(leafModel.requestAt(3), "LEAF SUMMARY") {
		t.Error("leafModel request[3] missing LEAF SUMMARY")
	}
	if got := midModel.requestCount(); got != 2 {
		t.Errorf("midModel requests = %d, want 2", got)
	}
	if got := rootModel.requestCount(); got != 2 {
		t.Errorf("rootModel requests = %d, want 2", got)
	}
	if callerCfg.Summarizer != nil {
		t.Errorf("callerCfg.Summarizer was mutated to %v, want nil", callerCfg.Summarizer)
	}
}

func TestAgentTool_CompactionSkipsNestedPostInvocationWhenNotAlreadyCompacted(t *testing.T) {
	t.Parallel()

	sum := &countingSummarizer{summary: "CALLER SLIDING WINDOW"}
	toolModel := &compactionTestModel{
		name: "tool_model",
		responses: []*model.LLMResponse{
			textReply("nested single-call answer", 200),
		},
	}
	toolAgent, err := llmagent.New(llmagent.Config{
		Name:  "tool_agent",
		Model: toolModel,
	})
	if err != nil {
		t.Fatalf("llmagent.New(tool_agent) error = %v", err)
	}
	rootModel := &compactionTestModel{
		name: "root_model",
		responses: []*model.LLMResponse{
			callReply("tool_agent", map[string]any{"request": "quick check"}, 10),
			textReply("root answer", 10),
		},
	}
	rootAgent, err := llmagent.New(llmagent.Config{
		Name:  "root_agent",
		Model: rootModel,
		Tools: []tool.Tool{agenttool.New(toolAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(root_agent) error = %v", err)
	}

	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             rootAgent,
		SessionService:    svc,
		AutoCreateSession: true,
		Compaction: &compaction.Config{
			CompactionInterval: 1,
			OverlapSize:        0,
			TokenThreshold:     100,
			EventRetentionSize: 1,
			Summarizer:         sum,
		},
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	gotText, err := runAndFinalText(t, t.Context(), r, "u", "s", "go")
	if err != nil {
		t.Fatalf("r.Run() error = %v", err)
	}
	if gotText != "root answer" {
		t.Errorf("final text = %q, want %q", gotText, "root answer")
	}
	if got := toolModel.requestCount(); got != 1 {
		t.Errorf("toolModel requests = %d, want 1", got)
	}
	if got := sum.Calls(); got != 1 {
		t.Errorf("summarizer.Calls() = %d, want 1 (caller sliding window only)", got)
	}
}
