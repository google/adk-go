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
	"fmt"
	"iter"
	"net/http"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
	"google.golang.org/adk/v2/tool/functiontool"
)

type cacheRecordedCall struct {
	userText                 string
	cacheConfig              *model.ContextCacheConfig
	cacheMetadata            *model.CacheMetadata
	previousPromptTokenCount int32
	ledger                   *llminternal.ContextCacheLedger
}

type cacheScriptedStep struct {
	resp *model.LLMResponse
	err  error
}

type cacheRecordingModel struct {
	name  string
	steps []cacheScriptedStep

	mu    sync.Mutex
	calls []cacheRecordedCall
}

func (m *cacheRecordingModel) Name() string {
	if m.name != "" {
		return m.name
	}
	return "cache-recording-model"
}

func (m *cacheRecordingModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *cacheRecordingModel) GenerateContent(ctx context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		var metaCopy *model.CacheMetadata
		if req.CacheMetadata != nil {
			cp := *req.CacheMetadata
			metaCopy = &cp
		}
		rec := cacheRecordedCall{
			userText:                 firstUserText(req.Contents),
			cacheConfig:              llminternal.CloneContextCacheConfig(req.CacheConfig),
			cacheMetadata:            metaCopy,
			previousPromptTokenCount: req.PreviousPromptTokenCount,
			ledger:                   llminternal.ContextCacheLedgerFromContext(ctx),
		}

		m.mu.Lock()
		idx := len(m.calls)
		m.calls = append(m.calls, rec)
		var step cacheScriptedStep
		if len(m.steps) > 0 {
			step = m.steps[min(idx, len(m.steps)-1)]
		}
		m.mu.Unlock()

		if step.err != nil {
			yield(nil, step.err)
			return
		}
		if step.resp == nil {
			yield(&model.LLMResponse{Content: genai.NewContentFromText("ok", genai.RoleModel)}, nil)
			return
		}
		yield(step.resp, nil)
	}
}

func (m *cacheRecordingModel) snapshot() []cacheRecordedCall {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.calls)
}

func firstUserText(contents []*genai.Content) string {
	for _, c := range contents {
		if c == nil || c.Role != genai.RoleUser {
			continue
		}
		for _, p := range c.Parts {
			if p != nil && p.Text != "" {
				return p.Text
			}
		}
	}
	return ""
}

func cacheCallResponse(name string, args map[string]any) *model.LLMResponse {
	return &model.LLMResponse{
		Content: &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{
				genai.NewPartFromFunctionCall(name, args),
			},
		},
	}
}

func cacheTextResponse(text string) *model.LLMResponse {
	return &model.LLMResponse{
		Content: genai.NewContentFromText(text, genai.RoleModel),
	}
}

func runCacheTurn(t *testing.T, r *runner.Runner, userID, sessionID, text string) {
	t.Helper()
	for _, err := range r.Run(t.Context(), userID, sessionID, genai.NewContentFromText(text, genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("runner.Run() error = %v", err)
		}
	}
}

func TestAgentTool_ContextCache_ZeroDefaultAndHTTPOptions(t *testing.T) {
	timeout := 15 * time.Second
	attempts := int32(3)
	parentCache := &model.ContextCacheConfig{
		TTL:            0,
		CacheIntervals: 0,
		MinTokens:      256,
		CreateHTTPOptions: &genai.HTTPOptions{
			Headers: http.Header{"X-Env": []string{"prod"}},
			ExtraBody: map[string]any{
				"nested": map[string]any{"tier": "gold"},
			},
			Timeout: &timeout,
			RetryOptions: &genai.HTTPRetryOptions{
				Attempts: &attempts,
			},
		},
	}

	var childBeforeMutation *model.ContextCacheConfig
	childModel := &cacheRecordingModel{
		name:  "child-model",
		steps: []cacheScriptedStep{{resp: cacheTextResponse("child done")}},
	}
	childAgent, err := llmagent.New(llmagent.Config{
		Name:  "child_agent",
		Model: childModel,
		BeforeModelCallbacks: []llmagent.BeforeModelCallback{
			func(_ agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
				childBeforeMutation = llminternal.CloneContextCacheConfig(req.CacheConfig)
				if req.CacheConfig != nil {
					req.CacheConfig.TTL = 999 * time.Second
					req.CacheConfig.MinTokens = 9999
					req.CacheConfig.CacheIntervals = 50
					if req.CacheConfig.CreateHTTPOptions != nil {
						req.CacheConfig.CreateHTTPOptions.Headers.Set("X-Env", "mutated")
						if nested, ok := req.CacheConfig.CreateHTTPOptions.ExtraBody["nested"].(map[string]any); ok {
							nested["tier"] = "mutated"
						}
						if req.CacheConfig.CreateHTTPOptions.Timeout != nil {
							*req.CacheConfig.CreateHTTPOptions.Timeout = time.Second
						}
						if req.CacheConfig.CreateHTTPOptions.RetryOptions != nil && req.CacheConfig.CreateHTTPOptions.RetryOptions.Attempts != nil {
							*req.CacheConfig.CreateHTTPOptions.RetryOptions.Attempts = 9
						}
					}
				}
				return nil, nil
			},
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New(child) error = %v", err)
	}

	parentModel := &cacheRecordingModel{
		name: "parent-model",
		steps: []cacheScriptedStep{
			{resp: cacheCallResponse("child_agent", map[string]any{"request": "hello"})},
			{resp: cacheTextResponse("parent done")},
		},
	}
	parentAgent, err := llmagent.New(llmagent.Config{
		Name:  "parent_agent",
		Model: parentModel,
		Tools: []tool.Tool{agenttool.New(childAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(parent) error = %v", err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "cache_app",
		Agent:             parentAgent,
		ContextCache:      parentCache,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	runCacheTurn(t, r, "u", "s", "go")

	wantChildTimeout := 15 * time.Second
	wantChildAttempts := int32(3)
	wantChildCfg := &model.ContextCacheConfig{
		TTL:            300 * time.Second,
		CacheIntervals: 0,
		MinTokens:      256,
		CreateHTTPOptions: &genai.HTTPOptions{
			Headers: http.Header{"X-Env": []string{"prod"}},
			ExtraBody: map[string]any{
				"nested": map[string]any{"tier": "gold"},
			},
			Timeout: &wantChildTimeout,
			RetryOptions: &genai.HTTPRetryOptions{
				Attempts: &wantChildAttempts,
			},
		},
	}
	if diff := cmp.Diff(wantChildCfg, childBeforeMutation); diff != "" {
		t.Errorf("child pre-callback CacheConfig mismatch (-want +got):\n%s", diff)
	}

	wantParentTimeout := 15 * time.Second
	wantParentAttempts := int32(3)
	wantParentCfg := &model.ContextCacheConfig{
		TTL:            0,
		CacheIntervals: 0,
		MinTokens:      256,
		CreateHTTPOptions: &genai.HTTPOptions{
			Headers: http.Header{"X-Env": []string{"prod"}},
			ExtraBody: map[string]any{
				"nested": map[string]any{"tier": "gold"},
			},
			Timeout: &wantParentTimeout,
			RetryOptions: &genai.HTTPRetryOptions{
				Attempts: &wantParentAttempts,
			},
		},
	}
	parentCalls := parentModel.snapshot()
	if len(parentCalls) != 2 {
		t.Fatalf("parent call count = %d, want 2", len(parentCalls))
	}
	for i, call := range parentCalls {
		if diff := cmp.Diff(wantParentCfg, call.cacheConfig); diff != "" {
			t.Errorf("parent call %d CacheConfig mismatch (-want +got):\n%s", i, diff)
		}
	}
	if diff := cmp.Diff(wantParentCfg, parentCache); diff != "" {
		t.Errorf("original parentCache mutated (-want +got):\n%s", diff)
	}
}

func TestAgentTool_ContextCache_BoundaryTTLs(t *testing.T) {
	tests := []struct {
		name         string
		parentTTL    time.Duration
		wantChildTTL time.Duration
	}{
		{
			name:         "minimum valid 1s",
			parentTTL:    time.Second,
			wantChildTTL: time.Second,
		},
		{
			name:         "exact cap 300s",
			parentTTL:    300 * time.Second,
			wantChildTTL: 300 * time.Second,
		},
		{
			name:         "just above cap 300s plus 1ms",
			parentTTL:    300*time.Second + time.Millisecond,
			wantChildTTL: 300 * time.Second,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			childModel := &cacheRecordingModel{
				name:  "child-model",
				steps: []cacheScriptedStep{{resp: cacheTextResponse("child done")}},
			}
			childAgent, err := llmagent.New(llmagent.Config{Name: "child_agent", Model: childModel})
			if err != nil {
				t.Fatalf("llmagent.New(child) error = %v", err)
			}

			parentModel := &cacheRecordingModel{
				name: "parent-model",
				steps: []cacheScriptedStep{
					{resp: cacheCallResponse("child_agent", map[string]any{"request": "hello"})},
					{resp: cacheTextResponse("parent done")},
				},
			}
			parentAgent, err := llmagent.New(llmagent.Config{
				Name:  "parent_agent",
				Model: parentModel,
				Tools: []tool.Tool{agenttool.New(childAgent, nil)},
			})
			if err != nil {
				t.Fatalf("llmagent.New(parent) error = %v", err)
			}

			r, err := runner.New(runner.Config{
				AppName:           "boundary_app",
				Agent:             parentAgent,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
				ContextCache: &model.ContextCacheConfig{
					TTL:            tt.parentTTL,
					MinTokens:      128,
					CacheIntervals: 6,
				},
			})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}

			runCacheTurn(t, r, "u", "s", "go")

			childCalls := childModel.snapshot()
			if len(childCalls) != 1 {
				t.Fatalf("child call count = %d, want 1", len(childCalls))
			}
			wantChild := &model.ContextCacheConfig{
				TTL:            tt.wantChildTTL,
				MinTokens:      128,
				CacheIntervals: 6,
			}
			if diff := cmp.Diff(wantChild, childCalls[0].cacheConfig); diff != "" {
				t.Errorf("child CacheConfig mismatch (-want +got):\n%s", diff)
			}

			wantParent := &model.ContextCacheConfig{
				TTL:            tt.parentTTL,
				MinTokens:      128,
				CacheIntervals: 6,
			}
			parentCalls := parentModel.snapshot()
			if len(parentCalls) != 2 {
				t.Fatalf("parent call count = %d, want 2", len(parentCalls))
			}
			for i, call := range parentCalls {
				if diff := cmp.Diff(wantParent, call.cacheConfig); diff != "" {
					t.Errorf("parent call %d CacheConfig mismatch (-want +got):\n%s", i, diff)
				}
			}
		})
	}
}

func TestAgentTool_ContextCache_DisabledParent(t *testing.T) {
	t.Run("runner without context cache", func(t *testing.T) {
		childModel := &cacheRecordingModel{
			name:  "child-model",
			steps: []cacheScriptedStep{{resp: cacheTextResponse("child done")}},
		}
		childAgent, err := llmagent.New(llmagent.Config{Name: "child_agent", Model: childModel})
		if err != nil {
			t.Fatalf("llmagent.New(child) error = %v", err)
		}

		parentModel := &cacheRecordingModel{
			name: "parent-model",
			steps: []cacheScriptedStep{
				{resp: cacheCallResponse("child_agent", map[string]any{"request": "hello"})},
				{resp: cacheTextResponse("parent done")},
			},
		}
		parentAgent, err := llmagent.New(llmagent.Config{
			Name:  "parent_agent",
			Model: parentModel,
			Tools: []tool.Tool{agenttool.New(childAgent, nil)},
		})
		if err != nil {
			t.Fatalf("llmagent.New(parent) error = %v", err)
		}

		r, err := runner.New(runner.Config{
			AppName:           "disabled_app",
			Agent:             parentAgent,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
			ContextCache:      nil,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}

		runCacheTurn(t, r, "u", "s", "go")

		childCalls := childModel.snapshot()
		if len(childCalls) != 1 {
			t.Fatalf("child call count = %d, want 1", len(childCalls))
		}
		if childCalls[0].cacheConfig != nil || childCalls[0].cacheMetadata != nil || childCalls[0].previousPromptTokenCount != 0 {
			t.Errorf("child call got CacheConfig=%+v CacheMetadata=%+v PreviousPromptTokenCount=%d, want all empty",
				childCalls[0].cacheConfig, childCalls[0].cacheMetadata, childCalls[0].previousPromptTokenCount)
		}
	})

	t.Run("standalone tool context", func(t *testing.T) {
		childModel := &cacheRecordingModel{
			name:  "child-model",
			steps: []cacheScriptedStep{{resp: cacheTextResponse("child done")}},
		}
		childAgent, err := llmagent.New(llmagent.Config{Name: "child_agent", Model: childModel})
		if err != nil {
			t.Fatalf("llmagent.New(child) error = %v", err)
		}

		svc := session.InMemoryService()
		created, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "standalone_app", UserID: "u", SessionID: "s"})
		if err != nil {
			t.Fatalf("session.Create() error = %v", err)
		}
		ictx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:   childAgent,
			Session: created.Session,
		})
		toolCtx := agent.NewToolContext(ictx, "call-1", &session.EventActions{}, nil)

		tl, ok := agenttool.New(childAgent, nil).(runnableAgentTool)
		if !ok {
			t.Fatal("agenttool.New() does not implement runnableAgentTool")
		}
		if _, err := tl.Run(toolCtx, map[string]any{"request": "hello"}); err != nil {
			t.Fatalf("Run() error = %v", err)
		}

		childCalls := childModel.snapshot()
		if len(childCalls) != 1 {
			t.Fatalf("child call count = %d, want 1", len(childCalls))
		}
		if childCalls[0].cacheConfig != nil || childCalls[0].cacheMetadata != nil || childCalls[0].previousPromptTokenCount != 0 {
			t.Errorf("child call got CacheConfig=%+v CacheMetadata=%+v PreviousPromptTokenCount=%d, want all empty",
				childCalls[0].cacheConfig, childCalls[0].cacheMetadata, childCalls[0].previousPromptTokenCount)
		}
	})
}

func TestAgentTool_ContextCache_ActiveCacheAndParentIsolation(t *testing.T) {
	expireAt := time.Unix(7200, 0).UTC()
	parentMeta := &model.CacheMetadata{
		CacheName:       "cachedContents/parent",
		ExpireTime:      expireAt,
		InvocationsUsed: 1,
		Fingerprint:     "parent-fp",
		ContentsCount:   2,
	}
	childMeta := &model.CacheMetadata{
		CacheName:       "cachedContents/child",
		ExpireTime:      expireAt,
		InvocationsUsed: 1,
		Fingerprint:     "child-fp",
		ContentsCount:   1,
	}

	lookupTool, err := functiontool.New(
		functiontool.Config{Name: "lookup", Description: "Looks up a query."},
		func(_ agent.Context, _ struct{ Query string }) (map[string]any, error) {
			return map[string]any{"value": "found"}, nil
		},
	)
	if err != nil {
		t.Fatalf("functiontool.New(lookup) error = %v", err)
	}

	childStep0 := cacheCallResponse("lookup", map[string]any{"Query": "a"})
	childStep0.CacheMetadata = childMeta
	childStep0.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 4096}

	childModel := &cacheRecordingModel{
		name: "child-model",
		steps: []cacheScriptedStep{
			{resp: childStep0},
			{resp: cacheTextResponse("child done")},
		},
	}
	childAgent, err := llmagent.New(llmagent.Config{
		Name:  "child_agent",
		Model: childModel,
		Tools: []tool.Tool{lookupTool},
	})
	if err != nil {
		t.Fatalf("llmagent.New(child) error = %v", err)
	}

	parentStep0 := cacheCallResponse("child_agent", map[string]any{"request": "hello"})
	parentStep0.CacheMetadata = parentMeta
	parentStep0.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 8192}

	parentModel := &cacheRecordingModel{
		name: "parent-model",
		steps: []cacheScriptedStep{
			{resp: parentStep0},
			{resp: cacheTextResponse("parent done")},
		},
	}
	parentAgent, err := llmagent.New(llmagent.Config{
		Name:  "parent_agent",
		Model: parentModel,
		Tools: []tool.Tool{agenttool.New(childAgent, nil)},
	})
	if err != nil {
		t.Fatalf("llmagent.New(parent) error = %v", err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "isolation_app",
		Agent:             parentAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		ContextCache: &model.ContextCacheConfig{
			TTL:            1800 * time.Second,
			MinTokens:      1024,
			CacheIntervals: 5,
		},
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	runCacheTurn(t, r, "u", "s", "go")

	childCalls := childModel.snapshot()
	if len(childCalls) != 2 {
		t.Fatalf("child call count = %d, want 2", len(childCalls))
	}
	if childCalls[0].cacheMetadata != nil {
		t.Errorf("child call 0 CacheMetadata = %+v, want nil", childCalls[0].cacheMetadata)
	}
	if childCalls[0].previousPromptTokenCount != 0 {
		t.Errorf("child call 0 PreviousPromptTokenCount = %d, want 0", childCalls[0].previousPromptTokenCount)
	}
	wantChildMeta := &model.CacheMetadata{
		CacheName:       "cachedContents/child",
		ExpireTime:      expireAt,
		InvocationsUsed: 1,
		Fingerprint:     "child-fp",
		ContentsCount:   1,
	}
	if diff := cmp.Diff(wantChildMeta, childCalls[1].cacheMetadata); diff != "" {
		t.Errorf("child call 1 CacheMetadata mismatch (-want +got):\n%s", diff)
	}
	if childCalls[1].previousPromptTokenCount != 4096 {
		t.Errorf("child call 1 PreviousPromptTokenCount = %d, want 4096", childCalls[1].previousPromptTokenCount)
	}

	parentCalls := parentModel.snapshot()
	if len(parentCalls) != 2 {
		t.Fatalf("parent call count = %d, want 2", len(parentCalls))
	}
	wantParentMeta := &model.CacheMetadata{
		CacheName:       "cachedContents/parent",
		ExpireTime:      expireAt,
		InvocationsUsed: 1,
		Fingerprint:     "parent-fp",
		ContentsCount:   2,
	}
	if diff := cmp.Diff(wantParentMeta, parentCalls[1].cacheMetadata); diff != "" {
		t.Errorf("parent call 1 CacheMetadata mismatch (-want +got):\n%s", diff)
	}
	if parentCalls[1].previousPromptTokenCount != 8192 {
		t.Errorf("parent call 1 PreviousPromptTokenCount = %d, want 8192", parentCalls[1].previousPromptTokenCount)
	}
}

func TestAgentTool_ContextCache_CompositeAndNestedAgentTool(t *testing.T) {
	t.Run("sequential with grandchild agent tool", func(t *testing.T) {
		tests := []struct {
			name         string
			parentTTL    time.Duration
			wantChildTTL time.Duration
		}{
			{
				name:         "parent 1800s capped across hops",
				parentTTL:    1800 * time.Second,
				wantChildTTL: 300 * time.Second,
			},
			{
				name:         "parent 120s preserved across hops",
				parentTTL:    120 * time.Second,
				wantChildTTL: 120 * time.Second,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				leafModel := &cacheRecordingModel{
					name:  "leaf-model",
					steps: []cacheScriptedStep{{resp: cacheTextResponse("leaf done")}},
				}
				leafAgent, err := llmagent.New(llmagent.Config{Name: "leaf_agent", Model: leafModel})
				if err != nil {
					t.Fatalf("llmagent.New(leaf) error = %v", err)
				}

				stepAModel := &cacheRecordingModel{
					name:  "step-a-model",
					steps: []cacheScriptedStep{{resp: cacheTextResponse("step a done")}},
				}
				stepAAgent, err := llmagent.New(llmagent.Config{Name: "step_a", Model: stepAModel})
				if err != nil {
					t.Fatalf("llmagent.New(step_a) error = %v", err)
				}

				stepBModel := &cacheRecordingModel{
					name: "step-b-model",
					steps: []cacheScriptedStep{
						{resp: cacheCallResponse("leaf_agent", map[string]any{"request": "deep"})},
						{resp: cacheTextResponse("step b done")},
					},
				}
				stepBAgent, err := llmagent.New(llmagent.Config{
					Name:  "step_b",
					Model: stepBModel,
					Tools: []tool.Tool{agenttool.New(leafAgent, nil)},
				})
				if err != nil {
					t.Fatalf("llmagent.New(step_b) error = %v", err)
				}

				seqAgent, err := sequentialagent.New(sequentialagent.Config{
					AgentConfig: agent.Config{
						Name:      "seq_child",
						SubAgents: []agent.Agent{stepAAgent, stepBAgent},
					},
				})
				if err != nil {
					t.Fatalf("sequentialagent.New() error = %v", err)
				}

				parentModel := &cacheRecordingModel{
					name: "parent-model",
					steps: []cacheScriptedStep{
						{resp: cacheCallResponse("seq_child", map[string]any{"request": "run seq"})},
						{resp: cacheTextResponse("parent done")},
					},
				}
				parentAgent, err := llmagent.New(llmagent.Config{
					Name:  "parent_agent",
					Model: parentModel,
					Tools: []tool.Tool{agenttool.New(seqAgent, nil)},
				})
				if err != nil {
					t.Fatalf("llmagent.New(parent) error = %v", err)
				}

				r, err := runner.New(runner.Config{
					AppName:           "composite_app",
					Agent:             parentAgent,
					SessionService:    session.InMemoryService(),
					AutoCreateSession: true,
					ContextCache: &model.ContextCacheConfig{
						TTL:            tt.parentTTL,
						MinTokens:      512,
						CacheIntervals: 4,
					},
				})
				if err != nil {
					t.Fatalf("runner.New() error = %v", err)
				}

				runCacheTurn(t, r, "u", "s", "go")

				wantChild := &model.ContextCacheConfig{
					TTL:            tt.wantChildTTL,
					MinTokens:      512,
					CacheIntervals: 4,
				}
				for _, check := range []struct {
					label string
					calls []cacheRecordedCall
					minN  int
				}{
					{"step_a", stepAModel.snapshot(), 1},
					{"step_b", stepBModel.snapshot(), 2},
					{"leaf", leafModel.snapshot(), 1},
				} {
					if len(check.calls) != check.minN {
						t.Fatalf("%s call count = %d, want %d", check.label, len(check.calls), check.minN)
					}
					for i, call := range check.calls {
						if diff := cmp.Diff(wantChild, call.cacheConfig); diff != "" {
							t.Errorf("%s call %d CacheConfig mismatch (-want +got):\n%s", check.label, i, diff)
						}
					}
				}

				wantParent := &model.ContextCacheConfig{
					TTL:            tt.parentTTL,
					MinTokens:      512,
					CacheIntervals: 4,
				}
				parentCalls := parentModel.snapshot()
				if len(parentCalls) != 2 {
					t.Fatalf("parent call count = %d, want 2", len(parentCalls))
				}
				for i, call := range parentCalls {
					if diff := cmp.Diff(wantParent, call.cacheConfig); diff != "" {
						t.Errorf("parent call %d CacheConfig mismatch (-want +got):\n%s", i, diff)
					}
				}
			})
		}
	})

	t.Run("parallel child agent", func(t *testing.T) {
		branchAModel := &cacheRecordingModel{
			name:  "branch-a-model",
			steps: []cacheScriptedStep{{resp: cacheTextResponse("branch a done")}},
		}
		branchAAgent, err := llmagent.New(llmagent.Config{Name: "branch_a", Model: branchAModel})
		if err != nil {
			t.Fatalf("llmagent.New(branch_a) error = %v", err)
		}

		branchBModel := &cacheRecordingModel{
			name:  "branch-b-model",
			steps: []cacheScriptedStep{{resp: cacheTextResponse("branch b done")}},
		}
		branchBAgent, err := llmagent.New(llmagent.Config{Name: "branch_b", Model: branchBModel})
		if err != nil {
			t.Fatalf("llmagent.New(branch_b) error = %v", err)
		}

		parAgent, err := parallelagent.New(parallelagent.Config{
			AgentConfig: agent.Config{
				Name:      "par_child",
				SubAgents: []agent.Agent{branchAAgent, branchBAgent},
			},
		})
		if err != nil {
			t.Fatalf("parallelagent.New() error = %v", err)
		}

		parentModel := &cacheRecordingModel{
			name: "parent-model",
			steps: []cacheScriptedStep{
				{resp: cacheCallResponse("par_child", map[string]any{"request": "run parallel"})},
				{resp: cacheTextResponse("parent done")},
			},
		}
		parentAgent, err := llmagent.New(llmagent.Config{
			Name:  "parent_agent",
			Model: parentModel,
			Tools: []tool.Tool{agenttool.New(parAgent, nil)},
		})
		if err != nil {
			t.Fatalf("llmagent.New(parent) error = %v", err)
		}

		r, err := runner.New(runner.Config{
			AppName:           "parallel_app",
			Agent:             parentAgent,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
			ContextCache: &model.ContextCacheConfig{
				TTL:            1800 * time.Second,
				MinTokens:      512,
				CacheIntervals: 4,
			},
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}

		runCacheTurn(t, r, "u", "s", "go")

		wantChild := &model.ContextCacheConfig{
			TTL:            300 * time.Second,
			MinTokens:      512,
			CacheIntervals: 4,
		}
		for _, check := range []struct {
			label string
			calls []cacheRecordedCall
		}{
			{"branch_a", branchAModel.snapshot()},
			{"branch_b", branchBModel.snapshot()},
		} {
			if len(check.calls) != 1 {
				t.Fatalf("%s call count = %d, want 1", check.label, len(check.calls))
			}
			if diff := cmp.Diff(wantChild, check.calls[0].cacheConfig); diff != "" {
				t.Errorf("%s CacheConfig mismatch (-want +got):\n%s", check.label, diff)
			}
		}
	})
}

func TestAgentTool_ContextCache_InvalidContextConfigError(t *testing.T) {
	tests := []struct {
		name string
		cfg  *model.ContextCacheConfig
	}{
		{
			name: "negative TTL",
			cfg:  &model.ContextCacheConfig{TTL: -time.Second},
		},
		{
			name: "sub-second TTL",
			cfg:  &model.ContextCacheConfig{TTL: 500 * time.Millisecond},
		},
		{
			name: "cache intervals above maximum",
			cfg:  &model.ContextCacheConfig{CacheIntervals: 101},
		},
		{
			name: "negative min tokens",
			cfg:  &model.ContextCacheConfig{MinTokens: -1},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			childModel := &cacheRecordingModel{
				name:  "child-model",
				steps: []cacheScriptedStep{{resp: cacheTextResponse("unreachable")}},
			}
			childAgent, err := llmagent.New(llmagent.Config{Name: "child_agent", Model: childModel})
			if err != nil {
				t.Fatalf("llmagent.New(child) error = %v", err)
			}

			svc := session.InMemoryService()
			created, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "invalid_app", UserID: "u", SessionID: "s"})
			if err != nil {
				t.Fatalf("session.Create() error = %v", err)
			}

			ctx := llminternal.WithContextCacheConfig(t.Context(), tt.cfg)
			ictx := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
				Agent:   childAgent,
				Session: created.Session,
			})
			actions := &session.EventActions{SkipSummarization: true}
			toolCtx := agent.NewToolContext(ictx, "call-invalid", actions, nil)

			tl, ok := agenttool.New(childAgent, &agenttool.Config{SkipSummarization: true}).(runnableAgentTool)
			if !ok {
				t.Fatal("agenttool.New() does not implement runnableAgentTool")
			}

			_, runErr := tl.Run(toolCtx, map[string]any{"request": "hi"})
			if runErr == nil {
				t.Fatal("Run() error = nil, want validation error")
			}
			if !strings.Contains(runErr.Error(), "failed to create runner for agent") || !strings.Contains(runErr.Error(), "invalid ContextCache") {
				t.Errorf("Run() error = %q, want both %q and %q", runErr.Error(), "failed to create runner for agent", "invalid ContextCache")
			}
			if got := len(childModel.snapshot()); got != 0 {
				t.Errorf("child model call count = %d, want 0", got)
			}
			if actions.SkipSummarization {
				t.Error("actions.SkipSummarization = true after error, want false")
			}
		})
	}
}

func TestAgentTool_ContextCache_MidRunCancellationIsolatesParent(t *testing.T) {
	childModel := &cacheRecordingModel{
		name: "child-model",
		steps: []cacheScriptedStep{
			{err: context.Canceled},
		},
	}
	childAgent, err := llmagent.New(llmagent.Config{Name: "child_agent", Model: childModel})
	if err != nil {
		t.Fatalf("llmagent.New(child) error = %v", err)
	}

	parentModel := &cacheRecordingModel{
		name: "parent-model",
		steps: []cacheScriptedStep{
			{resp: cacheCallResponse("child_agent", map[string]any{"request": "cancel me"})},
			{resp: cacheTextResponse("parent recovered")},
		},
	}
	parentAgent, err := llmagent.New(llmagent.Config{
		Name:  "parent_agent",
		Model: parentModel,
		Tools: []tool.Tool{agenttool.New(childAgent, nil)},
		OnToolErrorCallbacks: []llmagent.OnToolErrorCallback{
			func(_ agent.Context, _ tool.Tool, _ map[string]any, _ error) (map[string]any, error) {
				return map[string]any{"status": "child_cancelled"}, nil
			},
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New(parent) error = %v", err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "cancel_app",
		Agent:             parentAgent,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		ContextCache: &model.ContextCacheConfig{
			TTL:            1800 * time.Second,
			MinTokens:      256,
			CacheIntervals: 5,
		},
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	runCacheTurn(t, r, "u", "s", "go")

	parentCalls := parentModel.snapshot()
	if len(parentCalls) != 2 {
		t.Fatalf("parent call count = %d, want 2", len(parentCalls))
	}
	if parentCalls[0].ledger == nil {
		t.Fatal("parent call 0 ledger = nil, want non-nil")
	}
	if parentCalls[1].ledger != parentCalls[0].ledger {
		t.Error("parent call 1 ledger differs from call 0 ledger, want same ledger")
	}
	if parentCalls[1].cacheConfig == nil || parentCalls[1].cacheConfig.TTL != 1800*time.Second {
		t.Errorf("parent call 1 CacheConfig = %+v, want TTL 1800s", parentCalls[1].cacheConfig)
	}

	childCalls := childModel.snapshot()
	if len(childCalls) != 1 {
		t.Fatalf("child call count = %d, want 1", len(childCalls))
	}
	if childCalls[0].ledger == nil {
		t.Fatal("child call 0 ledger = nil, want non-nil")
	}
	if childCalls[0].ledger == parentCalls[0].ledger {
		t.Error("child call 0 shared parent's ContextCacheLedger, want isolated ledger")
	}
	if childCalls[0].cacheConfig == nil || childCalls[0].cacheConfig.TTL != 300*time.Second {
		t.Errorf("child call 0 CacheConfig = %+v, want TTL 300s", childCalls[0].cacheConfig)
	}
}

func TestAgentTool_ContextCache_ConcurrentCalls(t *testing.T) {
	childModel := &cacheRecordingModel{
		name:  "shared-child-model",
		steps: []cacheScriptedStep{{resp: cacheTextResponse("ok")}},
	}
	childAgent, err := llmagent.New(llmagent.Config{Name: "shared_child", Model: childModel})
	if err != nil {
		t.Fatalf("llmagent.New(child) error = %v", err)
	}
	sharedTool := agenttool.New(childAgent, nil)

	workers := []struct {
		tag           string
		parentTTL     time.Duration
		wantChildTTL  time.Duration
		wantMinTokens int32
	}{
		{tag: "worker-0", parentTTL: 60 * time.Second, wantChildTTL: 60 * time.Second, wantMinTokens: 100},
		{tag: "worker-1", parentTTL: 120 * time.Second, wantChildTTL: 120 * time.Second, wantMinTokens: 200},
		{tag: "worker-2", parentTTL: 240 * time.Second, wantChildTTL: 240 * time.Second, wantMinTokens: 300},
		{tag: "worker-3", parentTTL: 300 * time.Second, wantChildTTL: 300 * time.Second, wantMinTokens: 400},
		{tag: "worker-4", parentTTL: 450 * time.Second, wantChildTTL: 300 * time.Second, wantMinTokens: 500},
		{tag: "worker-5", parentTTL: 600 * time.Second, wantChildTTL: 300 * time.Second, wantMinTokens: 600},
		{tag: "worker-6", parentTTL: 1200 * time.Second, wantChildTTL: 300 * time.Second, wantMinTokens: 700},
		{tag: "worker-7", parentTTL: 1800 * time.Second, wantChildTTL: 300 * time.Second, wantMinTokens: 800},
	}

	var wg sync.WaitGroup
	errs := make(chan error, len(workers))

	for i, w := range workers {
		wg.Add(1)
		go func(idx int, tag string, parentTTL time.Duration, minTokens int32) {
			defer wg.Done()
			parentModel := &cacheRecordingModel{
				name: fmt.Sprintf("parent-%d", idx),
				steps: []cacheScriptedStep{
					{resp: cacheCallResponse("shared_child", map[string]any{"request": tag})},
					{resp: cacheTextResponse("done")},
				},
			}
			parentAgent, err := llmagent.New(llmagent.Config{
				Name:  fmt.Sprintf("parent_%d", idx),
				Model: parentModel,
				Tools: []tool.Tool{sharedTool},
			})
			if err != nil {
				errs <- fmt.Errorf("%s: llmagent.New: %w", tag, err)
				return
			}
			r, err := runner.New(runner.Config{
				AppName:           fmt.Sprintf("app_%d", idx),
				Agent:             parentAgent,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
				ContextCache: &model.ContextCacheConfig{
					TTL:            parentTTL,
					MinTokens:      minTokens,
					CacheIntervals: 5,
				},
			})
			if err != nil {
				errs <- fmt.Errorf("%s: runner.New: %w", tag, err)
				return
			}
			for _, runErr := range r.Run(t.Context(), tag, tag, genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
				if runErr != nil {
					errs <- fmt.Errorf("%s: Run: %w", tag, runErr)
					return
				}
			}
			pCalls := parentModel.snapshot()
			if len(pCalls) != 2 || pCalls[1].cacheConfig == nil || pCalls[1].cacheConfig.TTL != parentTTL {
				errs <- fmt.Errorf("%s: parent call 1 CacheConfig mismatch: %+v", tag, pCalls)
			}
		}(i, w.tag, w.parentTTL, w.wantMinTokens)
	}
	wg.Wait()
	close(errs)

	for err := range errs {
		t.Error(err)
	}

	childCalls := childModel.snapshot()
	if len(childCalls) != len(workers) {
		t.Fatalf("child call count = %d, want %d", len(childCalls), len(workers))
	}

	byTag := make(map[string]*model.ContextCacheConfig, len(childCalls))
	for _, call := range childCalls {
		byTag[call.userText] = call.cacheConfig
	}
	for _, w := range workers {
		got, ok := byTag[w.tag]
		if !ok {
			t.Errorf("missing child call for %q", w.tag)
			continue
		}
		want := &model.ContextCacheConfig{
			TTL:            w.wantChildTTL,
			MinTokens:      w.wantMinTokens,
			CacheIntervals: 5,
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("%s child CacheConfig mismatch (-want +got):\n%s", w.tag, diff)
		}
	}
}
