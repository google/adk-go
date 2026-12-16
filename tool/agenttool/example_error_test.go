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
	"log"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

// When a sub-agent leaves no text but an event with an ErrorMessage, that
// message is the tool's result, so the calling model sees why the sub-agent
// failed and no OnToolErrorCallback runs.
func ExampleNew_subAgentErrorMessage() {
	ctx := context.Background()

	remoteLookup, err := agent.New(agent.Config{
		Name:        "remote_lookup",
		Description: "Looks up directory records from an upstream service.",
		Run: func(invCtx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(invCtx, invCtx.InvocationID())
				ev.Author = "remote_lookup"
				ev.ErrorCode = "UNAVAILABLE"
				ev.ErrorMessage = "directory service unavailable"
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	assistant, err := llmagent.New(llmagent.Config{
		Name: "assistant",
		OnToolErrorCallbacks: []llmagent.OnToolErrorCallback{
			func(agent.Context, tool.Tool, map[string]any, error) (map[string]any, error) {
				fmt.Println("on_tool_error called")
				return nil, nil
			},
		},
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromFunctionCall("remote_lookup", map[string]any{"request": "alice"}, genai.RoleModel),
			genai.NewContentFromText("The directory is unavailable.", genai.RoleModel),
		}},
		Tools: []tool.Tool{agenttool.New(remoteLookup, nil)},
	})
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "lookup_app",
		Agent:             assistant,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}
	for ev, err := range r.Run(ctx, "user", "s1", genai.NewContentFromText("Find Alice.", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil {
				fmt.Printf("tool result=%q\n", p.FunctionResponse.Response["result"])
			} else if p.Text != "" {
				fmt.Printf("%s: %s\n", ev.Author, p.Text)
			}
		}
	}

	// Output:
	// tool result="directory service unavailable"
	// assistant: The directory is unavailable.
}
