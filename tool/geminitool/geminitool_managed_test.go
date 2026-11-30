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

package geminitool_test

import (
	"context"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool/geminitool"
)

func TestBuiltInTools_ManagedAgentContext(t *testing.T) {
	var nilCtx context.Context
	if googlellm.IsManagedAgentContext(nilCtx) {
		t.Fatal("IsManagedAgentContext(nil) = true, want false")
	}
	if googlellm.IsManagedAgentContext(t.Context()) {
		t.Fatal("IsManagedAgentContext(unmarked) = true, want false")
	}
	markedBase := googlellm.ContextWithManagedAgent(t.Context())
	if !googlellm.IsManagedAgentContext(markedBase) {
		t.Fatal("IsManagedAgentContext(ContextWithManagedAgent(ctx)) = false, want true")
	}

	unmarkedCtx := agent.NewContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{}))
	markedCtx := agent.NewContext(icontext.NewInvocationContext(markedBase, icontext.InvocationContextParams{}))

	tools := []struct {
		name      string
		processor toolinternal.RequestProcessor
		wantTool  *genai.Tool
	}{
		{
			name:      "google_search",
			processor: geminitool.GoogleSearch{},
			wantTool:  &genai.Tool{GoogleSearch: &genai.GoogleSearch{}},
		},
		{
			name:      "url_context",
			processor: geminitool.UrlContext{},
			wantTool:  &genai.Tool{URLContext: &genai.URLContext{}},
		},
	}

	for _, tc := range tools {
		t.Run(tc.name+"/nil_context_rejects_empty_model", func(t *testing.T) {
			req := &model.LLMRequest{Model: ""}
			err := tc.processor.ProcessRequest(nil, req)
			if err == nil || !strings.Contains(err.Error(), "not supported for model") {
				t.Fatalf("ProcessRequest(nil, empty model) error = %v, want substring %q", err, "not supported for model")
			}
		})

		t.Run(tc.name+"/unmarked_context_rejects_empty_model", func(t *testing.T) {
			req := &model.LLMRequest{Model: ""}
			err := tc.processor.ProcessRequest(unmarkedCtx, req)
			if err == nil || !strings.Contains(err.Error(), "not supported for model") {
				t.Fatalf("ProcessRequest(unmarked, empty model) error = %v, want substring %q", err, "not supported for model")
			}
		})

		t.Run(tc.name+"/managed_agent_context_allows_empty_model", func(t *testing.T) {
			req := &model.LLMRequest{Model: ""}
			if err := tc.processor.ProcessRequest(markedCtx, req); err != nil {
				t.Fatalf("ProcessRequest(marked, empty model) unexpected error = %v", err)
			}
			if req.Model != "" {
				t.Errorf("req.Model = %q, want \"\"", req.Model)
			}
			if req.Config == nil {
				t.Fatal("req.Config = nil, want populated Tools")
			}
			want := []*genai.Tool{tc.wantTool}
			if diff := cmp.Diff(want, req.Config.Tools); diff != "" {
				t.Errorf("req.Config.Tools mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
