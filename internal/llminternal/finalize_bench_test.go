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

package llminternal

import (
	"fmt"
	"testing"
	"time"

	"google.golang.org/genai"

	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

var (
	benchEventSink *session.Event
	benchIDsSink   []string
)

func benchFinalizeTools() map[string]tool.Tool {
	tools := make(map[string]tool.Tool, 10)
	for i := range 7 {
		name := fmt.Sprintf("ordinary_%d", i)
		tools[name] = &mockFunctionTool{name: name}
	}
	for i := range 3 {
		name := fmt.Sprintf("long_running_%d", i)
		tools[name] = &longRunningMockTool{mockFunctionTool: mockFunctionTool{name: name}}
	}
	return tools
}

func benchFinalizeCases() []struct {
	name    string
	content *genai.Content
} {
	fc := func(name, id string) *genai.Part {
		return &genai.Part{FunctionCall: &genai.FunctionCall{Name: name, ID: id}}
	}
	return []struct {
		name    string
		content *genai.Content
	}{
		{
			name:    "text",
			content: genai.NewContentFromText("hello world", genai.RoleModel),
		},
		{
			name:    "ordinary_fc",
			content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{fc("ordinary_0", "fc-0")}},
		},
		{
			name:    "1_lr",
			content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{fc("long_running_0", "lr-0")}},
		},
		{
			name: "3_lr",
			content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
				fc("long_running_0", "lr-0"),
				fc("long_running_1", "lr-1"),
				fc("long_running_2", "lr-2"),
			}},
		},
	}
}

func BenchmarkFinalizeModelResponseEvent(b *testing.B) {
	fixedTime := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	ctx := platform.WithTimeProvider(b.Context(), func() time.Time { return fixedTime })
	invCtx := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		InvocationID: "inv-bench",
		Agent:        &mockAgent{name: "agent-bench"},
		Branch:       "root",
	})
	tools := benchFinalizeTools()
	stateDelta := map[string]any{}
	artifactDelta := map[string]int64{}
	f := &Flow{}

	for _, bc := range benchFinalizeCases() {
		b.Run(bc.name, func(b *testing.B) {
			resp := &responseWithEventID{
				LLMResponse: &model.LLMResponse{Content: bc.content},
				eventID:     "ev-bench",
			}
			b.ReportAllocs()
			for b.Loop() {
				benchEventSink = f.finalizeModelResponseEvent(invCtx, resp, tools, stateDelta, artifactDelta)
			}
		})
	}
}

func BenchmarkFindLongRunningFunctionCallIDs(b *testing.B) {
	tools := benchFinalizeTools()
	for _, bc := range benchFinalizeCases() {
		b.Run(bc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				benchIDsSink = findLongRunningFunctionCallIDs(bc.content, tools)
			}
		})
	}
}
