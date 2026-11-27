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

package loadmemorytool_test

import (
	"context"
	"strings"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/loadmemorytool"
)

type mockMemory struct {
	memories []memory.Entry
	err      error
}

func (m *mockMemory) AddSessionToMemory(ctx context.Context, s session.Session) error {
	return nil
}

func (m *mockMemory) SearchMemory(ctx context.Context, query string) (*memory.SearchResponse, error) {
	if m.err != nil {
		return nil, m.err
	}
	return &memory.SearchResponse{Memories: m.memories}, nil
}

func TestLoadMemoryTool_BasicProperties(t *testing.T) {
	tool := loadmemorytool.New()

	if got := tool.Name(); got != "load_memory" {
		t.Errorf("Name() = %v, want load_memory", got)
	}
	if got := tool.Description(); got != "Loads the memory for the current user." {
		t.Errorf("Description() = %v, want 'Loads the memory for the current user.'", got)
	}
	if got := tool.IsLongRunning(); got != false {
		t.Errorf("IsLongRunning() = %v, want false", got)
	}
}

func TestLoadMemoryTool_Run(t *testing.T) {
	tool := loadmemorytool.New()

	tests := []struct {
		name     string
		args     map[string]any
		memories []memory.Entry
		wantLen  int
		wantErr  bool
	}{
		{
			name:     "empty memories",
			args:     map[string]any{"query": "test query"},
			memories: []memory.Entry{},
			wantLen:  0,
		},
		{
			name: "single memory entry",
			args: map[string]any{"query": "test query"},
			memories: []memory.Entry{
				{
					Author:    "user",
					Timestamp: time.Date(2025, 1, 1, 12, 0, 0, 0, time.UTC),
					Content:   genai.NewContentFromText("Hello world", genai.RoleUser),
				},
			},
			wantLen: 1,
		},
		{
			name: "multiple memory entries",
			args: map[string]any{"query": "search term"},
			memories: []memory.Entry{
				{
					Author:    "user",
					Timestamp: time.Date(2025, 1, 1, 12, 0, 0, 0, time.UTC),
					Content:   genai.NewContentFromText("First memory", genai.RoleUser),
				},
				{
					Author:    "assistant",
					Timestamp: time.Date(2025, 1, 2, 12, 0, 0, 0, time.UTC),
					Content:   genai.NewContentFromText("Second memory", genai.RoleModel),
				},
			},
			wantLen: 2,
		},
		{
			name:    "missing query parameter",
			args:    map[string]any{},
			wantErr: true,
		},
		{
			name:    "invalid query type",
			args:    map[string]any{"query": 123},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tc := createToolContext(t, &mockMemory{memories: tt.memories})

			result, err := tool.Run(tc, tt.args)
			if (err != nil) != tt.wantErr {
				t.Fatalf("Run() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}

			memories, ok := result["memories"].([]memory.Entry)
			if !ok {
				t.Fatalf("result['memories'] is not []memory.Entry, got %T", result["memories"])
			}
			if len(memories) != tt.wantLen {
				t.Errorf("Run() returned %d memories, want %d", len(memories), tt.wantLen)
			}
		})
	}
}

func TestLoadMemoryTool_ProcessRequest(t *testing.T) {
	tool := loadmemorytool.New()

	tc := createToolContext(t, &mockMemory{})
	llmRequest := &model.LLMRequest{}

	requestProcessor, ok := tool.(toolinternal.RequestProcessor)
	if !ok {
		t.Fatal("loadMemoryTool does not implement RequestProcessor")
	}

	err := requestProcessor.ProcessRequest(tc, llmRequest)
	if err != nil {
		t.Fatalf("ProcessRequest failed: %v", err)
	}

	if llmRequest.Config == nil || llmRequest.Config.SystemInstruction == nil {
		t.Fatal("ProcessRequest did not set SystemInstruction")
	}

	instruction := llmRequest.Config.SystemInstruction.Parts[0].Text
	if !strings.Contains(instruction, "You have memory") {
		t.Errorf("Instruction should contain 'You have memory', got: %v", instruction)
	}
	if !strings.Contains(instruction, "load_memory") {
		t.Errorf("Instruction should contain 'load_memory', got: %v", instruction)
	}
}

// TestLoadMemoryTool_RunWithoutQuery checks the error a call without query
// gets, which the flow sends the model as the function response's "error":
// the mandatory-parameter text that names the missing argument and asks the
// model to retry with it.
func TestLoadMemoryTool_RunWithoutQuery(t *testing.T) {
	tc := createToolContext(t, &mockMemory{})

	_, err := loadmemorytool.New().Run(tc, map[string]any{})

	const want = "Invoking `load_memory()` failed as the following mandatory input parameters are not present:\nquery\n" +
		"You could retry calling this tool, but it is IMPORTANT for you to provide all the mandatory parameters."
	if err == nil || err.Error() != want {
		t.Errorf("Run() error = %v, want %q", err, want)
	}
}

// TestLoadMemoryTool_ProcessRequestInstruction checks the whole system
// instruction: the paragraph "\nYou have memory. ...\n", leading and trailing
// newline included, appended after a blank line.
func TestLoadMemoryTool_ProcessRequestInstruction(t *testing.T) {
	tc := createToolContext(t, &mockMemory{})
	req := &model.LLMRequest{Config: &genai.GenerateContentConfig{SystemInstruction: genai.NewContentFromText("X", genai.RoleUser)}}

	if err := loadmemorytool.New().(toolinternal.RequestProcessor).ProcessRequest(tc, req); err != nil {
		t.Fatalf("ProcessRequest() error = %v", err)
	}

	const want = "X\n\n\nYou have memory. You can use it to answer questions. If any questions need\n" +
		"you to look up the memory, you should call load_memory function with a query.\n"
	if got := req.Config.SystemInstruction.Parts[0].Text; got != want {
		t.Errorf("system instruction = %q, want %q", got, want)
	}
}

func createToolContext(t *testing.T, mem *mockMemory) agent.Context {
	t.Helper()

	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Memory: mem,
	})

	return agent.NewToolContext(ctx, "", nil, nil)
}
