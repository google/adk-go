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

package llmagent_test

import (
	"context"
	"iter"
	"strings"
	"sync/atomic"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// serviceTierCountingModel answers every call with "ok" and counts the calls.
type serviceTierCountingModel struct {
	calls atomic.Int32
}

func (m *serviceTierCountingModel) Name() string { return "counting-model" }

func (m *serviceTierCountingModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *serviceTierCountingModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.calls.Add(1)
		yield(&model.LLMResponse{
			Content:      genai.NewContentFromText("ok", genai.RoleModel),
			TurnComplete: true,
			FinishReason: genai.FinishReasonStop,
		}, nil)
	}
}

// runWithServiceTier runs one turn of an LLM agent with cfg and returns the
// number of model calls and the first error the runner yielded.
func runWithServiceTier(t *testing.T, cfg agent.RunConfig) (int32, error) {
	t.Helper()
	ctx := t.Context()
	m := &serviceTierCountingModel{}
	a, err := llmagent.New(llmagent.Config{Name: "a", Model: m})
	if err != nil {
		t.Fatal(err)
	}
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{AppName: "app", Agent: a, SessionService: svc})
	if err != nil {
		t.Fatal(err)
	}
	cr, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u"})
	if err != nil {
		t.Fatal(err)
	}
	for _, err := range r.Run(ctx, "u", cr.Session.ID(), genai.NewContentFromText("hi", genai.RoleUser), cfg) {
		if err != nil {
			return m.calls.Load(), err
		}
	}
	return m.calls.Load(), nil
}

func TestLLMAgent_DeferredServiceTierWithSSEFailsBeforeModelCall(t *testing.T) {
	tests := []struct {
		name string
		tier model.ServiceTier
	}{
		{name: "constant", tier: model.ServiceTierDeferred},
		{name: "literal", tier: model.ServiceTier("deferred")},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			calls, err := runWithServiceTier(t, agent.RunConfig{
				ServiceTier:   tc.tier,
				StreamingMode: agent.StreamingModeSSE,
			})
			if err == nil {
				t.Fatal("Run() error = nil, want an error about the deferred service tier")
			}
			if !strings.Contains(err.Error(), `service tier "deferred"`) {
				t.Errorf("Run() error = %q, want it to name the deferred service tier", err)
			}
			if calls != 0 {
				t.Errorf("model calls = %d, want 0", calls)
			}
		})
	}
}

func TestLLMAgent_ServiceTierRunsWhenServable(t *testing.T) {
	tests := []struct {
		name string
		cfg  agent.RunConfig
	}{
		{name: "deferred_without_streaming", cfg: agent.RunConfig{ServiceTier: model.ServiceTierDeferred}},
		{name: "deferred_streaming_none", cfg: agent.RunConfig{ServiceTier: model.ServiceTierDeferred, StreamingMode: agent.StreamingModeNone}},
		{name: "flex_with_sse", cfg: agent.RunConfig{ServiceTier: model.ServiceTierFlex, StreamingMode: agent.StreamingModeSSE}},
		{name: "standard_with_sse", cfg: agent.RunConfig{ServiceTier: model.ServiceTierStandard, StreamingMode: agent.StreamingModeSSE}},
		{name: "priority_with_sse", cfg: agent.RunConfig{ServiceTier: model.ServiceTierPriority, StreamingMode: agent.StreamingModeSSE}},
		{name: "unknown_tier_with_sse", cfg: agent.RunConfig{ServiceTier: model.ServiceTier("future-tier"), StreamingMode: agent.StreamingModeSSE}},
		{name: "empty_tier_with_sse", cfg: agent.RunConfig{StreamingMode: agent.StreamingModeSSE}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			calls, err := runWithServiceTier(t, tc.cfg)
			if err != nil {
				t.Fatalf("Run() error = %v, want nil", err)
			}
			if calls != 1 {
				t.Errorf("model calls = %d, want 1", calls)
			}
		})
	}
}
