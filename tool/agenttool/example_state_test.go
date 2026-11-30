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

// The wrapped agent's session starts with the caller's app name, user ID and
// state, and the state the wrapped agent writes reaches the caller's session.
func ExampleNew_statePropagation() {
	ctx := context.Background()

	writer, err := llmagent.New(llmagent.Config{
		Name:        "itinerary_writer",
		Description: "Drafts an itinerary from the user's preferences.",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cb agent.Context) (*genai.Content, error) {
				city, err := cb.State().Get("city")
				if err != nil {
					return nil, err
				}
				fmt.Printf("sub-agent app=%s user=%s city=%v\n", cb.AppName(), cb.UserID(), city)
				if err := cb.State().Set("itinerary", fmt.Sprintf("2 days in %v", city)); err != nil {
					return nil, err
				}
				return nil, nil
			},
		},
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromText("Itinerary drafted.", genai.RoleModel),
		}},
	})
	if err != nil {
		log.Fatal(err)
	}

	assistant, err := llmagent.New(llmagent.Config{
		Name: "assistant",
		Model: &scriptedTurnModel{turns: []*genai.Content{
			genai.NewContentFromFunctionCall("itinerary_writer", map[string]any{"request": "plan trip"}, genai.RoleModel),
			genai.NewContentFromText("Your trip is ready.", genai.RoleModel),
		}},
		Tools: []tool.Tool{agenttool.New(writer, nil)},
	})
	if err != nil {
		log.Fatal(err)
	}

	svc := session.InMemoryService()
	created, err := svc.Create(ctx, &session.CreateRequest{
		AppName: "travel_app",
		UserID:  "alice",
		State:   map[string]any{"city": "Kyoto"},
	})
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.Config{
		AppName:        "travel_app",
		Agent:          assistant,
		SessionService: svc,
	})
	if err != nil {
		log.Fatal(err)
	}
	for _, err := range r.Run(ctx, "alice", created.Session.ID(), genai.NewContentFromText("Plan my trip.", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
	}

	stored, err := svc.Get(ctx, &session.GetRequest{
		AppName:   "travel_app",
		UserID:    "alice",
		SessionID: created.Session.ID(),
	})
	if err != nil {
		log.Fatal(err)
	}
	itinerary, err := stored.Session.State().Get("itinerary")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("parent itinerary=%v\n", itinerary)

	// Output:
	// sub-agent app=travel_app user=alice city=Kyoto
	// parent itinerary=2 days in Kyoto
}
