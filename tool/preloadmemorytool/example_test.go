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

package preloadmemorytool_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log"
	"strings"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/preloadmemorytool"
)

func ExampleNew() {
	ctx := context.Background()
	sessionSvc := session.InMemoryService()
	memorySvc := &fixedMemoryService{
		entries: []memory.Entry{
			{
				Timestamp: time.Date(2026, time.May, 4, 9, 30, 0, 0, time.UTC),
				Author:    "user",
				Content:   genai.NewContentFromText("I prefer jasmine green tea.", genai.RoleUser),
			},
			{
				Timestamp: time.Date(2026, time.May, 4, 9, 30, 5, 0, time.UTC),
				Author:    "assistant",
				Content: &genai.Content{
					Role: genai.RoleModel,
					Parts: []*genai.Part{
						{Text: "User stated tea preference.", Thought: true},
						{Text: "Noted your preference for jasmine green tea."},
					},
				},
			},
			{
				// Entries whose only text is a thought yield no visible text and are omitted.
				Timestamp: time.Date(2026, time.May, 4, 9, 31, 0, 0, time.UTC),
				Author:    "assistant",
				Content: &genai.Content{
					Role:  genai.RoleModel,
					Parts: []*genai.Part{{Text: "internal reasoning only", Thought: true}},
				},
			},
		},
	}

	llm := &preloadScriptedModel{
		replies: []string{
			"You prefer jasmine green tea.",
			"Nice image.",
		},
	}
	teaAgent, err := llmagent.New(llmagent.Config{
		Name:        "tea_agent",
		Model:       llm,
		Instruction: "Answer questions concisely.",
		Tools:       []tool.Tool{preloadmemorytool.New()},
	})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "tea_app",
		Agent:             teaAgent,
		SessionService:    sessionSvc,
		MemoryService:     memorySvc,
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}

	// Non-empty, non-thought Text parts across UserContent are joined with spaces to form the query.
	userMsg := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			genai.NewPartFromText("What tea"),
			genai.NewPartFromText("do I prefer?"),
		},
	}
	for _, err := range r.Run(ctx, "alice", "s1", userMsg, agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
	}
	fmt.Println("search query:", memorySvc.queries[0])
	fmt.Println("declared tools:", llm.toolCounts[0])
	_, pastBlock, _ := strings.Cut(llm.sysInstructions[0], "<PAST_CONVERSATIONS>\n")
	pastBlock, _, _ = strings.Cut(pastBlock, "\n</PAST_CONVERSATIONS>")
	fmt.Println("preloaded block:")
	fmt.Println(pastBlock)

	// A message with no non-empty, non-thought Text parts skips SearchMemory completely.
	imageOnly := &genai.Content{
		Role:  genai.RoleUser,
		Parts: []*genai.Part{{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{0x89, 0x50}}}},
	}
	for _, err := range r.Run(ctx, "alice", "s1", imageOnly, agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
	}
	fmt.Println("total searches after image-only turn:", len(memorySvc.queries))

	// Output:
	// search query: What tea do I prefer?
	// declared tools: 0
	// preloaded block:
	// Time: 2026-05-04T09:30:00Z
	// user: I prefer jasmine green tea.
	// Time: 2026-05-04T09:30:05Z
	// assistant: Noted your preference for jasmine green tea.
	// total searches after image-only turn: 1
}

type fixedMemoryService struct {
	entries []memory.Entry
	queries []string
}

func (s *fixedMemoryService) AddSessionToMemory(context.Context, session.Session) error {
	return nil
}

func (s *fixedMemoryService) SearchMemory(_ context.Context, req *memory.SearchRequest) (*memory.SearchResponse, error) {
	s.queries = append(s.queries, req.Query)
	return &memory.SearchResponse{Memories: s.entries}, nil
}

type preloadScriptedModel struct {
	replies         []string
	sysInstructions []string
	toolCounts      []int
}

func (m *preloadScriptedModel) Name() string { return "scripted" }

func (m *preloadScriptedModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *preloadScriptedModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	sysText := ""
	toolCount := 0
	if req.Config != nil {
		toolCount = len(req.Config.Tools)
		if req.Config.SystemInstruction != nil {
			var parts []string
			for _, p := range req.Config.SystemInstruction.Parts {
				if p.Text != "" {
					parts = append(parts, p.Text)
				}
			}
			sysText = strings.Join(parts, "\n")
		}
	}
	m.sysInstructions = append(m.sysInstructions, sysText)
	m.toolCounts = append(m.toolCounts, toolCount)
	return func(yield func(*model.LLMResponse, error) bool) {
		if len(m.replies) == 0 {
			yield(nil, errors.New("script exhausted"))
			return
		}
		reply := m.replies[0]
		m.replies = m.replies[1:]
		yield(&model.LLMResponse{
			Content:      genai.NewContentFromText(reply, genai.RoleModel),
			FinishReason: genai.FinishReasonStop,
		}, nil)
	}
}
