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

package agent_test

import (
	"fmt"
	"log"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
)

// FindAgent searches an agent and its descendants, depth first, and returns
// the agent values that were built, so a lookup of a workflow agent returns
// that workflow agent. FindSubAgent leaves out the agent it is called on.
func ExampleAgent_findAgent() {
	newLeaf := func(name string) agent.Agent {
		a, err := agent.New(agent.Config{Name: name})
		if err != nil {
			log.Fatal(err)
		}
		return a
	}
	pipeline, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{
		Name:      "pipeline",
		SubAgents: []agent.Agent{newLeaf("draft"), newLeaf("review")},
	}})
	if err != nil {
		log.Fatal(err)
	}
	root, err := agent.New(agent.Config{Name: "root", SubAgents: []agent.Agent{pipeline}})
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println(root.FindAgent("pipeline") == pipeline)
	fmt.Println(root.FindAgent("review").Name())
	fmt.Println(root.FindAgent("root") == root)
	fmt.Println(root.FindSubAgent("root") == nil)
	fmt.Println(root.FindAgent("missing") == nil)
	// Output:
	// true
	// review
	// true
	// true
	// true
}
