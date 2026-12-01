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

package adka2a

import (
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	iagent "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/workflowwalk"
	"google.golang.org/adk/v2/workflow"
)

// subject is what one primary skill describes: an agent, or a node of a graph
// workflow that does not wrap an agent. It hides which of the two it is from
// the skill and sentence builders.
type subject struct {
	name, description string
	// agent is the agent described, or nil for a node that wraps none.
	agent agent.Agent
	// state is never nil; a node that wraps no agent gets the state of a
	// custom agent, as an agent foreign to this module does.
	state *iagent.State
	// llm is the LLM state of an LLM agent, and nil otherwise.
	llm *llminternal.State
	// children lists the subject's children when called.
	children func() []subject
}

// subjectOfAgent describes a. Its children are a's sub-agents or, for a
// workflow agent, the nodes of its graph.
func subjectOfAgent(a agent.Agent) subject {
	s := subject{
		name:        a.Name(),
		description: a.Description(),
		agent:       a,
		state:       getInternalState(a),
	}
	if la, ok := a.(llminternal.Agent); ok {
		s.llm = llminternal.Reveal(la)
	}
	if s.state.AgentType == iagent.TypeWorkflowAgent {
		s.children = func() []subject {
			nodes := graphNodes(workflowEdges(a))
			children := make([]subject, len(nodes))
			for i, n := range nodes {
				children[i] = nodeSubject(n)
			}
			return children
		}
		return s
	}
	s.children = func() []subject {
		subAgents := a.SubAgents()
		children := make([]subject, len(subAgents))
		for i, sub := range subAgents {
			children[i] = subjectOfAgent(sub)
		}
		return children
	}
	return s
}

// workflowEdges returns the edges a workflow agent was configured with, or
// nil when a is not a workflow agent. It reads the agent state's Config.
func workflowEdges(a agent.Agent) []workflow.Edge {
	internalAgent, ok := a.(iagent.Agent)
	if !ok {
		return nil
	}
	cfg, ok := iagent.Reveal(internalAgent).Config.(workflowagent.Config)
	if !ok {
		return nil
	}
	return cfg.Edges
}

// graphNodes returns the nodes of edges except workflow.Start, each once, in
// order of first appearance, From before To. graphNodes keys nodes by name,
// which identifies one node for any edges workflow.New accepts, since it
// rejects two nodes with one name.
func graphNodes(edges []workflow.Edge) []workflow.Node {
	seen := map[string]bool{workflow.Start.Name(): true}
	var nodes []workflow.Node
	for _, e := range edges {
		for _, n := range []workflow.Node{e.From, e.To} {
			if seen[n.Name()] {
				continue
			}
			seen[n.Name()] = true
			nodes = append(nodes, n)
		}
	}
	return nodes
}

// nodeSubject describes a graph node: the agent an *workflow.AgentNode wraps,
// or a leaf subject of the node's own name and description.
//
// A nested *workflow.WorkflowNode is a leaf too: it does not expose the edges
// of its inner graph, so the nodes of that graph are not described.
func nodeSubject(n workflow.Node) subject {
	if an, ok := n.(*workflow.AgentNode); ok && workflowwalk.WalkAgents != nil {
		if agents := workflowwalk.WalkAgents([]workflow.Edge{{From: workflow.Start, To: an}}); len(agents) == 1 {
			return subjectOfAgent(agents[0])
		}
	}
	return subject{
		name:        n.Name(),
		description: n.Description(),
		state:       &iagent.State{AgentType: iagent.TypeCustomAgent},
		children:    func() []subject { return nil },
	}
}
