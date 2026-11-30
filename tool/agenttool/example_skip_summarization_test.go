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
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

// With SkipSummarization, a successful call ends the calling agent's turn
// with the tool's response, without another call to its model. A failed call,
// here an output schema mismatch, goes back to the calling model, which can
// recover.
func ExampleConfig_skipSummarization() {
	ctx := context.Background()

	translator, err := llmagent.New(llmagent.Config{
		Name:        "translator",
		Description: "Translates phrases into French as structured JSON.",
		OutputSchema: &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"translation": {Type: genai.TypeString},
			},
			Required: []string{"translation"},
		},
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromText("not-json", genai.RoleModel),
			genai.NewContentFromText(`{"translation":"Bonjour"}`, genai.RoleModel),
		}},
	})
	if err != nil {
		log.Fatal(err)
	}

	assistant, err := llmagent.New(llmagent.Config{
		Name: "assistant",
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromFunctionCall("translator", map[string]any{"request": "Hello"}, genai.RoleModel),
			genai.NewContentFromText("Translation failed; please retry.", genai.RoleModel),
			genai.NewContentFromFunctionCall("translator", map[string]any{"request": "Hello"}, genai.RoleModel),
		}},
		Tools: []tool.Tool{agenttool.New(translator, &agenttool.Config{SkipSummarization: true})},
	})
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "translate_app",
		Agent:             assistant,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}

	for i, sessionID := range []string{"s_err", "s_ok"} {
		fmt.Printf("-- run %d\n", i+1)
		for ev, err := range r.Run(ctx, "user", sessionID, genai.NewContentFromText("Say hello.", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				log.Fatal(err)
			}
			if ev.Content == nil {
				continue
			}
			for _, p := range ev.Content.Parts {
				switch {
				case p.FunctionResponse != nil:
					_, hasErr := p.FunctionResponse.Response["error"]
					fmt.Printf("function_response error=%v skip_summarization=%v\n", hasErr, ev.Actions.SkipSummarization)
				case p.Text != "":
					fmt.Printf("text: %s\n", p.Text)
				}
			}
		}
	}

	// Output:
	// -- run 1
	// function_response error=true skip_summarization=false
	// text: Translation failed; please retry.
	// -- run 2
	// function_response error=false skip_summarization=true
	// text: {"translation":"Bonjour"}
}
