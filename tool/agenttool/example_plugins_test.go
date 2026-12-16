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
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

// By default, plugins registered on the calling runner propagate into the
// wrapped agent's sub-runner. Setting DisablePlugins on Config runs the
// wrapped agent in an isolated sub-runner with no plugins, while the calling
// runner's BeforeToolCallback and AfterToolCallback still observe the outer
// tool call itself.
func ExampleConfig_disablePlugins() {
	ctx := context.Background()

	sharedSub, err := llmagent.New(llmagent.Config{
		Name:        "shared_helper",
		Description: "Inherits caller plugins.",
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromText("shared reply", genai.RoleModel),
		}},
	})
	if err != nil {
		log.Fatal(err)
	}
	isolatedSub, err := llmagent.New(llmagent.Config{
		Name:        "isolated_helper",
		Description: "Runs without caller plugins.",
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromText("isolated reply", genai.RoleModel),
		}},
	})
	if err != nil {
		log.Fatal(err)
	}

	coordinator, err := llmagent.New(llmagent.Config{
		Name: "coordinator",
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromFunctionCall("shared_helper", map[string]any{"request": "first"}, genai.RoleModel),
			genai.NewContentFromFunctionCall("isolated_helper", map[string]any{"request": "second"}, genai.RoleModel),
			genai.NewContentFromText("All done.", genai.RoleModel),
		}},
		Tools: []tool.Tool{
			agenttool.New(sharedSub, nil),
			agenttool.New(isolatedSub, &agenttool.Config{DisablePlugins: true}),
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	audit, err := plugin.New(plugin.Config{
		Name: "audit",
		BeforeAgentCallback: func(cb agent.Context) (*genai.Content, error) {
			fmt.Println("before_agent:", cb.AgentName())
			return nil, nil
		},
		BeforeToolCallback: func(_ agent.Context, tl tool.Tool, _ map[string]any) (map[string]any, error) {
			fmt.Println("before_tool:", tl.Name())
			return nil, nil
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             coordinator,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{audit}},
	})
	if err != nil {
		log.Fatal(err)
	}
	for _, err := range r.Run(ctx, "user", "s1", genai.NewContentFromText("Run helpers.", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
	}

	// Output:
	// before_agent: coordinator
	// before_tool: shared_helper
	// before_agent: shared_helper
	// before_tool: isolated_helper
}
