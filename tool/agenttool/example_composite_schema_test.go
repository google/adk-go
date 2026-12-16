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
	"log"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

// An agent tool wrapping a composite agent takes its arguments from the
// first sub-agent's InputSchema and validates its result against the last
// sub-agent's OutputSchema. A JSON object result is the tool response.
func ExampleNew_sequentialAgentSchemas() {
	ctx := context.Background()

	parser, err := llmagent.New(llmagent.Config{
		Name: "query_parser",
		InputSchema: &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"topic": {Type: genai.TypeString},
				"limit": {Type: genai.TypeInteger},
			},
			Required: []string{"topic", "limit"},
		},
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromText("parsed topic", genai.RoleModel),
		}},
	})
	if err != nil {
		log.Fatal(err)
	}

	formatter, err := llmagent.New(llmagent.Config{
		Name: "report_formatter",
		OutputSchema: &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"summary": {Type: genai.TypeString},
				"sources": {Type: genai.TypeInteger},
			},
			Required: []string{"summary", "sources"},
		},
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromText(`{"summary":"Go concurrency","sources":3}`, genai.RoleModel),
		}},
	})
	if err != nil {
		log.Fatal(err)
	}

	pipeline, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:        "research_pipeline",
			Description: "Parses a research topic and formats a structured summary.",
			SubAgents:   []agent.Agent{parser, formatter},
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	coordinator, err := llmagent.New(llmagent.Config{
		Name: "coordinator",
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromFunctionCall("research_pipeline", map[string]any{"topic": "channels", "limit": 3.0}, genai.RoleModel),
			genai.NewContentFromText("Research complete.", genai.RoleModel),
		}},
		Tools: []tool.Tool{agenttool.New(pipeline, nil)},
	})
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "research_app",
		Agent:             coordinator,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}
	for ev, err := range r.Run(ctx, "user", "s1", genai.NewContentFromText("Research Go channels.", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil {
				resp := p.FunctionResponse.Response
				fmt.Printf("tool response summary=%v sources=%v\n", resp["summary"], resp["sources"])
			} else if p.Text != "" {
				fmt.Printf("%s: %s\n", ev.Author, p.Text)
			}
		}
	}

	// Output:
	// tool response summary=Go concurrency sources=3
	// coordinator: Research complete.
}
