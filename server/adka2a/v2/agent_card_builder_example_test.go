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

package adka2a_test

import (
	"context"
	"fmt"
	"log"

	"github.com/a2aproject/a2a-go/v2/a2a"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/server/adka2a/v2"
)

func ExampleNewAgentCardBuilder() {
	weather, err := agent.New(agent.Config{Name: "weather", Description: "Reports the weather."})
	if err != nil {
		log.Fatal(err)
	}
	reports, err := agent.New(agent.Config{
		Name:        "reports",
		Description: "Answers questions about the weather.",
		SubAgents:   []agent.Agent{weather},
	})
	if err != nil {
		log.Fatal(err)
	}

	builder, err := adka2a.NewAgentCardBuilder(adka2a.AgentCardBuilderConfig{
		Agent:                reports,
		RPCURL:               "https://agents.example.com/a2a/",
		DefaultSkillSecurity: a2a.SecurityRequirementsOptions{{"apiKey": {}}},
	})
	if err != nil {
		log.Fatal(err)
	}
	card, err := builder.Build(context.Background())
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println(card.Name, card.SupportedInterfaces[0].URL)
	for _, skill := range card.Skills {
		fmt.Println(skill.ID, skill.SecurityRequirements)
	}
	// Output:
	// reports https://agents.example.com/a2a
	// reports [map[apiKey:[]]]
	// reports-sub-agents [map[apiKey:[]]]
	// weather_weather [map[apiKey:[]]]
}
