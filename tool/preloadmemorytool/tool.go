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

// Package preloadmemorytool provides a request-processing tool that
// automatically searches long-term memory for the current user at the start of
// each LLM request.
//
// Unlike [google.golang.org/adk/v2/tool/loadmemorytool], which exposes a
// function declaration for the model to call explicitly, [New] registers no
// function declaration: its ProcessRequest method runs before each model call
// of an invocation, queries [google.golang.org/adk/v2/agent.Context.SearchMemory]
// with the user's current text, and appends matching past conversations inside
// a <PAST_CONVERSATIONS> block on the request's system instruction. Using it
// requires a [google.golang.org/adk/v2/memory.Service] on
// [google.golang.org/adk/v2/runner.Config] (MemoryService) whenever an
// invocation carries non-empty user text.
package preloadmemorytool

import (
	"fmt"
	"strings"
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
)

// preloadInstructions is the block ProcessRequest appends to the system
// instruction. Its trailing newline is part of the text the model receives.
const preloadInstructions = `The following content is from your previous conversations with the user.
They may be useful for answering the user's current query.
<PAST_CONVERSATIONS>
%s
</PAST_CONVERSATIONS>
`

// preloadMemoryTool is a tool that preloads the memory for the current user.
// It is automatically executed for each LLM request and will not be called
// directly by the model.
type preloadMemoryTool struct {
	name        string
	description string
}

// New returns a preload_memory tool that searches memory before each LLM
// request and appends matching past conversations to the system instruction.
//
// The returned tool exposes no FunctionDeclaration and is never invoked
// directly by the model. Before each model call, ProcessRequest joins all
// non-empty, non-thought Text parts of ctx.UserContent() with single spaces to
// build the query; when ctx.UserContent() is nil or yields an empty query,
// ProcessRequest returns nil without calling ctx.SearchMemory. Otherwise
// ProcessRequest calls ctx.SearchMemory(ctx, query) and returns a wrapped error
// (ending the run) if the search fails or no memory service is configured on
// the runner.
//
// Matching entries have their non-empty, non-thought text parts joined with
// spaces; entries without extracted text are skipped before formatting
// timestamps or authors. When at least one entry yields text, ProcessRequest
// appends a <PAST_CONVERSATIONS> block containing optional "Time: <RFC3339>"
// lines and "<Author>: <text>" lines (or bare "<text>" when Author is empty)
// to req.Config.SystemInstruction.
//
// The returned tool holds no mutable state and is safe for concurrent use
// across goroutines and invocations.
func New() *preloadMemoryTool {
	return &preloadMemoryTool{
		name:        "preload_memory",
		description: "Preloads relevant memory for the current user.",
	}
}

// Name implements tool.Tool.
func (t *preloadMemoryTool) Name() string {
	return t.name
}

// Description implements tool.Tool.
func (t *preloadMemoryTool) Description() string {
	return t.description
}

// IsLongRunning implements tool.Tool.
func (t *preloadMemoryTool) IsLongRunning() bool {
	return false
}

// ProcessRequest processes the LLM request by searching memory using the user's
// current query and injecting relevant past conversations into system instructions.
func (t *preloadMemoryTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	userContent := ctx.UserContent()
	if userContent == nil {
		return nil
	}
	var queryParts []string
	for _, part := range userContent.Parts {
		if part == nil || part.Text == "" || part.Thought {
			continue
		}
		queryParts = append(queryParts, part.Text)
	}
	userQuery := strings.Join(queryParts, " ")
	if userQuery == "" {
		return nil
	}

	searchResponse, err := ctx.SearchMemory(ctx, userQuery)
	if err != nil {
		return fmt.Errorf("preload memory search failed: %w", err)
	}

	if searchResponse == nil || len(searchResponse.Memories) == 0 {
		return nil
	}

	memoryText := formatMemories(searchResponse.Memories)
	if memoryText == "" {
		return nil
	}

	utils.AppendInstructions(req, fmt.Sprintf(preloadInstructions, memoryText))
	return nil
}

func formatMemories(memories []memory.Entry) string {
	var lines []string
	for _, mem := range memories {
		memText := extractText(mem)
		if memText == "" {
			continue
		}

		if !mem.Timestamp.IsZero() {
			lines = append(lines, fmt.Sprintf("Time: %s", mem.Timestamp.Format(time.RFC3339)))
		}
		if mem.Author != "" {
			memText = fmt.Sprintf("%s: %s", mem.Author, memText)
		}
		lines = append(lines, memText)
	}
	return strings.Join(lines, "\n")
}

func extractText(mem memory.Entry) string {
	if mem.Content == nil || len(mem.Content.Parts) == 0 {
		return ""
	}

	var b strings.Builder
	for _, part := range mem.Content.Parts {
		if part == nil || part.Text == "" || part.Thought {
			continue
		}
		if b.Len() > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(part.Text)
	}
	return b.String()
}
