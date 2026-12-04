// Copyright 2025 Google LLC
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
	"context"
	"fmt"
	"log/slog"
	"slices"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	iagent "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/exampletool"
)

// skillSecurityMetadataKey is the key of a tool's custom metadata that holds
// the skill security of its tool skill.
const skillSecurityMetadataKey = "security"

// BuildAgentSkills attempts to create a list of [a2a.AgentSkill]s based on agent descriptions and types.
// This information can be used in [a2a.AgentCard] to help clients understand agent capabilities.
//
// The skills are the agent's own skills followed by a copy of each child's
// skills, one level deep. An LLM agent has a model skill, which carries the
// input texts of its example tool's fixed examples
// (exampletool.FixedExamples) and its response modalities as output modes; a
// skill for each of its tools except the example tool; and a planner skill
// and a code executor skill when it has a planner or a code executor. Any
// other agent has one skill that describes it and, when it has children, an
// orchestration skill. The children of a workflowagent agent are the nodes of
// its graph, in the order they first appear in its edges; a node that wraps
// an agent is described as that agent.
//
// BuildAgentSkills lists an LLM agent's Config.Tools and the tools
// llmagent.New adds, and calls no toolset, so the tools a toolset lists get
// no skill. Use [AgentCardBuilder] for a card that lists toolsets and carries
// skill security.
func BuildAgentSkills(agent agent.Agent) []a2a.AgentSkill {
	sb := &skillBuilder{listTools: stateTools, log: slog.New(slog.DiscardHandler)}
	// stateTools never fails and calls no user code, so skills cannot fail and
	// no context reaches a toolset.
	skills, _ := sb.skills(context.Background(), agent)
	return skills
}

// stateTools returns the tools of the LLM agent a without listing its
// toolsets: Config.Tools and the tools llmagent.New adds.
func stateTools(_ context.Context, a agent.Agent) ([]tool.Tool, error) {
	la, ok := a.(llminternal.Agent)
	if !ok {
		return nil, nil
	}
	return slices.Clone(llminternal.Reveal(la).Tools), nil
}

// skillBuilder builds the skills of an agent tree. BuildAgentSkills and
// AgentCardBuilder differ only in its fields.
type skillBuilder struct {
	// listTools returns the tools of an LLM agent. A returned error fails the
	// build.
	listTools func(ctx context.Context, a agent.Agent) ([]tool.Tool, error)
	// security is copied onto every skill, except a tool skill whose tool
	// overrides it.
	security a2a.SecurityRequirementsOptions
	// log receives the build's warnings. It is never nil.
	log *slog.Logger
}

// skills returns the primary skills of root followed by its child skills.
func (sb *skillBuilder) skills(ctx context.Context, root agent.Agent) ([]a2a.AgentSkill, error) {
	s := subjectOfAgent(root)
	primary, err := sb.primarySkills(ctx, s)
	if err != nil {
		return nil, err
	}
	children, err := sb.childSkills(ctx, s)
	if err != nil {
		return nil, err
	}
	return slices.Concat(primary, children), nil
}

func (sb *skillBuilder) primarySkills(ctx context.Context, s subject) ([]a2a.AgentSkill, error) {
	if s.llm != nil {
		return sb.llmSkills(ctx, s)
	}
	return sb.nonLLMSkills(s), nil
}

// childSkills copies the primary skills of each child of s, one level deep.
func (sb *skillBuilder) childSkills(ctx context.Context, s subject) ([]a2a.AgentSkill, error) {
	var result []a2a.AgentSkill
	for _, child := range s.children() {
		skills, err := sb.primarySkills(ctx, child)
		if err != nil {
			return nil, err
		}
		for _, subSkill := range skills {
			result = append(result, a2a.AgentSkill{
				ID:                   fmt.Sprintf("%s_%s", child.name, subSkill.ID),
				Name:                 fmt.Sprintf("%s: %s", child.name, subSkill.Name),
				Description:          subSkill.Description,
				Examples:             subSkill.Examples,
				InputModes:           subSkill.InputModes,
				OutputModes:          subSkill.OutputModes,
				Tags:                 slices.Concat([]string{fmt.Sprintf("sub_agent:%s", child.name)}, subSkill.Tags),
				SecurityRequirements: subSkill.SecurityRequirements,
			})
		}
	}
	return result, nil
}

// llmSkills returns the model skill of the LLM agent s, then its tool skills.
func (sb *skillBuilder) llmSkills(ctx context.Context, s subject) ([]a2a.AgentSkill, error) {
	tools, err := sb.listTools(ctx, s.agent)
	if err != nil {
		return nil, err
	}
	skills := []a2a.AgentSkill{{
		ID:                   s.name,
		Name:                 "model",
		Description:          buildLLMAgentDescription(s),
		Examples:             sb.examples(ctx, tools),
		OutputModes:          outputModes(s.llm),
		Tags:                 []string{"llm"},
		SecurityRequirements: copySecurity(sb.security),
	}}
	skills = append(skills, sb.toolSkills(ctx, s.name, tools)...)
	return skills, nil
}

// examples returns the input texts of the examples of the first example tool
// in tools that has a fixed list. An example tool with a Provider is skipped:
// its examples depend on the user query. An input's text parts are joined
// with "\n", and an input without text is left out.
func (sb *skillBuilder) examples(ctx context.Context, tools []tool.Tool) []string {
	for _, t := range tools {
		if !exampletool.IsExampleTool(t) {
			continue
		}
		examples, ok := exampletool.FixedExamples(t)
		if !ok {
			sb.log.DebugContext(ctx, "dynamic example provider skipped for the agent card", "tool", t.Name())
			continue
		}
		var inputs []string
		for _, e := range examples {
			if text := inputText(e); text != "" {
				inputs = append(inputs, text)
			}
		}
		return inputs
	}
	return nil
}

// inputText joins the text parts of e's input with "\n".
func inputText(e *exampletool.Example) string {
	if e == nil || e.Input == nil {
		return ""
	}
	var texts []string
	for _, p := range e.Input.Parts {
		if p != nil && p.Text != "" {
			texts = append(texts, p.Text)
		}
	}
	return strings.Join(texts, "\n")
}

// outputModes returns the response modalities of an LLM agent, or nil when
// it sets none.
func outputModes(llm *llminternal.State) []string {
	if llm.GenerateContentConfig == nil || len(llm.GenerateContentConfig.ResponseModalities) == 0 {
		return nil
	}
	return slices.Clone(llm.GenerateContentConfig.ResponseModalities)
}

// toolSkills returns one skill per tool, skipping the example tool, which is
// never declared to the model.
func (sb *skillBuilder) toolSkills(ctx context.Context, agentName string, tools []tool.Tool) []a2a.AgentSkill {
	var skills []a2a.AgentSkill
	for _, t := range tools {
		if exampletool.IsExampleTool(t) {
			continue
		}
		// Every tool skill gets the fallback when its tool's description is
		// empty, including the skill of a tool from a toolset.
		description := t.Description()
		if description == "" {
			description = fmt.Sprintf("Tool: %s", t.Name())
		}
		skills = append(skills, a2a.AgentSkill{
			ID:                   fmt.Sprintf("%s-%s", agentName, t.Name()),
			Name:                 t.Name(),
			Description:          description,
			Tags:                 []string{"llm", "tools"},
			SecurityRequirements: sb.toolSecurity(ctx, t),
		})
	}
	return skills
}

// toolSecurity returns the skill security of t's tool skill: the "security"
// value of t's custom metadata when it is a requirement list, and a copy of
// the default otherwise. A value of another shape is logged and ignored.
func (sb *skillBuilder) toolSecurity(ctx context.Context, t tool.Tool) a2a.SecurityRequirementsOptions {
	v, ok := tool.CustomMetadata(t)[skillSecurityMetadataKey]
	if !ok {
		return copySecurity(sb.security)
	}
	reqs, ok := parseSkillSecurity(v)
	if !ok {
		sb.log.WarnContext(ctx, "tool security metadata ignored", "tool", t.Name())
		return copySecurity(sb.security)
	}
	return reqs
}

// parseSkillSecurity returns v as a requirement list, and true, when v is a
// non-nil a2a.SecurityRequirementsOptions, a non-nil []map[string][]string,
// or the JSON shape of one: a non-nil []any of map[string]any whose values
// are []any of strings. An empty list gives a non-nil empty result and true:
// an explicit override with no requirements. A nil value of any of these
// types is not a list, so it gives nil and false, as an untyped nil does.
// The result shares nothing with v.
func parseSkillSecurity(v any) (a2a.SecurityRequirementsOptions, bool) {
	switch v := v.(type) {
	case a2a.SecurityRequirementsOptions:
		if v == nil {
			return nil, false
		}
		return copySecurity(v), true
	case []map[string][]string:
		if v == nil {
			return nil, false
		}
		reqs := make(a2a.SecurityRequirementsOptions, 0, len(v))
		for _, m := range v {
			req := make(a2a.SecurityRequirements, len(m))
			for scheme, scopes := range m {
				req[a2a.SecuritySchemeName(scheme)] = slices.Clone(a2a.SecuritySchemeScopes(scopes))
			}
			reqs = append(reqs, req)
		}
		return reqs, true
	case []any:
		if v == nil {
			return nil, false
		}
		reqs := make(a2a.SecurityRequirementsOptions, 0, len(v))
		for _, elem := range v {
			req, ok := parseRequirement(elem)
			if !ok {
				return nil, false
			}
			reqs = append(reqs, req)
		}
		return reqs, true
	default:
		return nil, false
	}
}

// parseRequirement returns v as one requirement object when v is a
// map[string]any whose values are []any of strings.
func parseRequirement(v any) (a2a.SecurityRequirements, bool) {
	m, ok := v.(map[string]any)
	if !ok {
		return nil, false
	}
	req := make(a2a.SecurityRequirements, len(m))
	for scheme, rawScopes := range m {
		list, ok := rawScopes.([]any)
		if !ok {
			return nil, false
		}
		scopes := make(a2a.SecuritySchemeScopes, 0, len(list))
		for _, s := range list {
			scope, ok := s.(string)
			if !ok {
				return nil, false
			}
			scopes = append(scopes, scope)
		}
		req[a2a.SecuritySchemeName(scheme)] = scopes
	}
	return req, true
}

// copySecurity returns nil when reqs is nil, and otherwise a copy of reqs,
// empty included, that shares no slice or map with it.
func copySecurity(reqs a2a.SecurityRequirementsOptions) a2a.SecurityRequirementsOptions {
	if reqs == nil {
		return nil
	}
	cp := make(a2a.SecurityRequirementsOptions, len(reqs))
	for i, req := range reqs {
		cp[i] = make(a2a.SecurityRequirements, len(req))
		for scheme, scopes := range req {
			cp[i][scheme] = slices.Clone(scopes)
		}
	}
	return cp
}

func (sb *skillBuilder) nonLLMSkills(s subject) []a2a.AgentSkill {
	children := s.children()
	skills := []a2a.AgentSkill{{
		ID:                   s.name,
		Name:                 getAgentSkillName(s.state),
		Description:          buildAgentDescription(s, children),
		Tags:                 []string{getAgentTypeTag(s.state)},
		SecurityRequirements: copySecurity(sb.security),
	}}
	if len(children) > 0 {
		skills = append(skills, sb.orchestrationSkill(s, children))
	}
	return skills
}

// orchestrationSkill describes the children of s. Its text lists each
// child's description alone, without the child's name.
func (sb *skillBuilder) orchestrationSkill(s subject, children []subject) a2a.AgentSkill {
	descriptions := make([]string, len(children))
	for i, child := range children {
		if child.description != "" {
			descriptions[i] = child.description
		} else {
			descriptions[i] = "No description"
		}
	}
	return a2a.AgentSkill{
		ID:                   fmt.Sprintf("%s-sub-agents", s.name),
		Name:                 "sub-agents",
		Description:          fmt.Sprintf("Orchestrates: %s", strings.Join(descriptions, "; ")),
		Tags:                 []string{getAgentTypeTag(s.state), "orchestration"},
		SecurityRequirements: copySecurity(sb.security),
	}
}

func buildAgentDescription(s subject, children []subject) string {
	descriptionParts := []string{}

	if s.description != "" {
		descriptionParts = append(descriptionParts, s.description)
	}

	if len(children) > 0 {
		switch s.state.AgentType {
		case iagent.TypeLoopAgent:
			descriptionParts = append(descriptionParts, buildLoopAgentDescription(s.state, children))
		case iagent.TypeParallelAgent:
			descriptionParts = append(descriptionParts, buildParallelAgentDescription(children))
		case iagent.TypeSequentialAgent:
			descriptionParts = append(descriptionParts, buildSequentialAgentDescription(children))
		case iagent.TypeWorkflowAgent:
			descriptionParts = append(descriptionParts, buildGraphWorkflowDescription(children))
		}
	}

	if len(descriptionParts) > 0 {
		return strings.Join(descriptionParts, " ")
	} else {
		return getDefaultAgentDescription(s.state)
	}
}

// childAction is what a workflow sentence says a child does: its
// description, or "execute the <name> agent".
func childAction(child subject) string {
	if child.description != "" {
		return child.description
	}
	return fmt.Sprintf("execute the %s agent", child.name)
}

func buildSequentialAgentDescription(children []subject) string {
	descriptions := make([]string, len(children))
	for i, child := range children {
		subDescription := childAction(child)
		switch i {
		case 0:
			descriptions[i] = fmt.Sprintf("First, this agent will %s.", subDescription)
		case len(children) - 1:
			descriptions[i] = fmt.Sprintf("Finally, this agent will %s.", subDescription)
		default:
			descriptions[i] = fmt.Sprintf("Then, this agent will %s.", subDescription)
		}
	}
	return strings.Join(descriptions, " ")
}

// listChildActions writes "This agent will A, B and C" for children doing A,
// B and C, with no space before a comma.
func listChildActions(children []subject) string {
	var b strings.Builder
	for i, child := range children {
		switch i {
		case 0:
			b.WriteString("This agent will " + childAction(child))
		case len(children) - 1:
			b.WriteString(" and " + childAction(child))
		default:
			b.WriteString(", " + childAction(child))
		}
	}
	return b.String()
}

func buildParallelAgentDescription(children []subject) string {
	return fmt.Sprintf("%s simultaneously.", listChildActions(children))
}

func buildLoopAgentDescription(state *iagent.State, children []subject) string {
	llmConfig, ok := state.Config.(loopagent.Config)
	if !ok {
		return ""
	}
	maxIterations := "unlimited"
	if llmConfig.MaxIterations > 0 {
		maxIterations = fmt.Sprintf("%d", llmConfig.MaxIterations)
	}
	return fmt.Sprintf("%s in a loop (max %s iterations).", listChildActions(children), maxIterations)
}

// buildGraphWorkflowDescription lists the nodes of a graph workflow, each as
// "<name>: <description without trailing dots>" or "<name>: execute the
// <name> node".
func buildGraphWorkflowDescription(nodes []subject) string {
	descriptions := make([]string, len(nodes))
	for i, n := range nodes {
		nodeDescription := fmt.Sprintf("execute the %s node", n.name)
		if n.description != "" {
			nodeDescription = strings.TrimRight(n.description, ".")
		}
		descriptions[i] = n.name + ": " + nodeDescription
	}
	return "This workflow orchestrates the following nodes: " + strings.Join(descriptions, "; ") + "."
}

// buildLLMAgentDescription describes an LLM agent by its own description
// alone. The agent card is a discovery document served without
// authentication, so it must not repeat the agent's instructions, which are
// not publishable content; adk-python's card builder makes the same choice.
func buildLLMAgentDescription(s subject) string {
	if s.description != "" {
		return s.description
	}
	return getDefaultAgentDescription(s.state)
}

func getDefaultAgentDescription(state *iagent.State) string {
	switch state.AgentType {
	case iagent.TypeLoopAgent:
		return "A loop workflow agent"
	case iagent.TypeSequentialAgent:
		return "A sequential workflow agent"
	case iagent.TypeParallelAgent:
		return "A parallel workflow agent"
	case iagent.TypeWorkflowAgent:
		return "A graph-based workflow agent"
	case iagent.TypeLLMAgent:
		return "An LLM-based agent"
	default:
		return "A custom agent"
	}
}

func getAgentTypeTag(state *iagent.State) string {
	switch state.AgentType {
	case iagent.TypeLoopAgent:
		return "loop_workflow"
	case iagent.TypeSequentialAgent:
		return "sequential_workflow"
	case iagent.TypeParallelAgent:
		return "parallel_workflow"
	case iagent.TypeWorkflowAgent:
		return "graph_workflow"
	case iagent.TypeLLMAgent:
		return "llm_agent"
	default:
		return "custom_agent"
	}
}

func getAgentSkillName(state *iagent.State) string {
	if state.AgentType == iagent.TypeLLMAgent {
		return "model"
	}
	if isWorkflowAgent(state) {
		return "workflow"
	}
	return "custom"
}

func getInternalState(agent agent.Agent) *iagent.State {
	if agent, ok := agent.(iagent.Agent); ok {
		return iagent.Reveal(agent)
	} else {
		return &iagent.State{AgentType: iagent.TypeCustomAgent}
	}
}

func isWorkflowAgent(state *iagent.State) bool {
	workflowAgents := []iagent.Type{iagent.TypeLoopAgent, iagent.TypeSequentialAgent, iagent.TypeParallelAgent, iagent.TypeWorkflowAgent}
	return slices.Contains(workflowAgents, state.AgentType)
}
