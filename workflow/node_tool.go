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

package workflow

import (
	"errors"
	"fmt"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolutils"
)

// NodeToolConfig configures a NodeTool.
type NodeToolConfig struct {
	// Node is the node the tool runs, such as a FunctionNode or a
	// WorkflowNode. Required. An AgentNode is rejected: agents are invoked
	// as sub-agents, not as tools.
	Node Node
	// Name is the tool's name. Empty means the node's name.
	Name string
	// Description is the tool's description. Empty means the node's
	// description, or "Executes the node: <node name>" when that is empty
	// too.
	Description string
}

// NodeTool exposes a workflow node as a tool an LLM agent can call.
//
// The model sees the node's input schema as the tool's parameters and its
// output schema, if any, as the tool's response schema. An input schema
// that is not an object is offered as the single required parameter
// "request". A call validates its arguments against the input schema, and
// runs the node as a dynamic child of the calling agent's node, on the
// branch "<branch>.<tool>@<function call id>", so its events stay out of
// the calling agent's model context. The node's output is the function
// response: a map as is, any other value under the key "result".
//
// Argument validation errors are returned to the model as an
// {"error": ...} response so it can retry. A failure of the node is
// returned as the node's own error, so the on-tool-error callbacks see the
// real cause. When the node pauses for human input, Run returns an error
// wrapping ErrNodeInterrupted and the calling agent's turn ends without a
// response to the call.
//
// The calling agent must run in the workflow runtime (a runner, or a
// workflow node), which supplies the scheduler the node runs on; elsewhere
// Run returns ErrInvalidRunNodeContext.
//
// Mirrors adk-python's tools/_node_tool.py.
type NodeTool struct {
	node        Node
	name        string
	description string
}

// NewNodeTool returns a NodeTool for cfg.Node.
//
// It fails when the node is an AgentNode, and when the node declares no
// input schema, unless it is a FunctionNode: a FunctionNode without one
// has no arguments to bind.
func NewNodeTool(cfg NodeToolConfig) (*NodeTool, error) {
	node := cfg.Node
	if node == nil {
		return nil, fmt.Errorf("NodeTool: node is nil")
	}
	if _, ok := node.(*AgentNode); ok {
		return nil, fmt.Errorf("Agent '%s' cannot be wrapped as a NodeTool. Agents should be invoked as Sub-Agents instead.", node.Name()) //nolint:staticcheck // adk-python's wording
	}
	if _, ok := node.(*FunctionNode); !ok && node.InputSchema() == nil {
		return nil, fmt.Errorf("Node '%s' does not have an input_schema defined. NodeTool requires an explicit input_schema on the wrapped node.", node.Name()) //nolint:staticcheck // adk-python's wording
	}
	name := cfg.Name
	if name == "" {
		name = node.Name()
	}
	description := cfg.Description
	if description == "" {
		description = node.Description()
	}
	if description == "" {
		description = "Executes the node: " + node.Name()
	}
	return &NodeTool{node: node, name: name, description: description}, nil
}

// Name implements tool.Tool.
func (t *NodeTool) Name() string { return t.name }

// Description implements tool.Tool.
func (t *NodeTool) Description() string { return t.description }

// IsLongRunning implements tool.Tool. A node tool answers its call in the
// same turn, or pauses the turn; it never answers later.
func (t *NodeTool) IsLongRunning() bool { return false }

// Node returns the node the tool runs.
func (t *NodeTool) Node() Node { return t.node }

// Declaration returns the function declaration the model sees.
func (t *NodeTool) Declaration() *genai.FunctionDeclaration {
	decl := &genai.FunctionDeclaration{
		Name:        t.name,
		Description: t.description,
	}
	if in := t.node.InputSchema(); in != nil {
		schema := in.Schema()
		if wrapsRequest(in) {
			// The model API requires an object schema for the parameters.
			schema = &jsonschema.Schema{
				Type:       "object",
				Properties: map[string]*jsonschema.Schema{"request": schema},
				Required:   []string{"request"},
			}
		}
		decl.ParametersJsonSchema = schema
	}
	if out := t.node.OutputSchema(); out != nil {
		decl.ResponseJsonSchema = out.Schema()
	}
	return decl
}

// ProcessRequest adds the tool's declaration to the request.
func (t *NodeTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, t)
}

// DisplayResultOnSkipSummarization reports that the node's output is still
// shown as text when a callback sets SkipSummarization, as for an agent
// tool: it is the answer, not an internal acknowledgement.
func (t *NodeTool) DisplayResultOnSkipSummarization() bool { return true }

// PausesOnNodeInterrupt reports that a pause of the node pauses the calling
// agent's turn instead of answering the call (toolinternal.NodePauser).
func (t *NodeTool) PausesOnNodeInterrupt() bool { return true }

// Run validates args against the node's input schema and runs the node.
func (t *NodeTool) Run(ctx agent.Context, args any) (map[string]any, error) {
	margs, ok := args.(map[string]any)
	if !ok && args != nil {
		return nil, fmt.Errorf("NodeTool %s expects map[string]any arguments, got %T", t.name, args)
	}
	var nodeInput any = margs
	if wrapsRequest(t.node.InputSchema()) {
		nodeInput = margs["request"]
	}

	nodeInput, err := t.node.ValidateInput(nodeInput)
	if err != nil {
		// The shape of a function tool's argument validation error, so the
		// model can correct its arguments and retry.
		return map[string]any{"error": fmt.Sprintf(
			"Invoking `%s()` failed due to argument validation errors:\n%v\nYou could retry calling this tool with corrected argument types.",
			t.name, err)}, nil
	}

	result, err := runNodeInToolContext(ctx, t.node, t.name, nodeInput)
	if err != nil {
		return nil, err
	}
	if result == nil {
		return map[string]any{"result": nil}, nil
	}
	if m, ok := result.(map[string]any); ok {
		return m, nil
	}
	return map[string]any{"result": result}, nil
}

// wrapsRequest reports whether a node's input schema is offered to the
// model under the "request" parameter: it is not an object schema.
func wrapsRequest(in *jsonschema.Resolved) bool {
	if in == nil || in.Schema() == nil {
		return false
	}
	return in.Schema().Type != "object"
}

// runNodeInToolContext runs node as a dynamic child of the agent node that
// owns the tool call in ctx, on an isolated tool branch.
//
// The child is keyed by the function call id, so repeated calls of the same
// tool get distinct node paths and do not share resume state. A numeric id
// is reserved for the scheduler's run counter, and an id holding a path
// separator cannot be a run id, so either falls back to the counter.
//
// A child that failed returns its own error rather than the scheduler's
// wrapping of it, so the tool pipeline runs the on-tool-error callbacks with
// the real cause. A child that paused returns an error wrapping
// ErrNodeInterrupted.
//
// Mirrors adk-python's _run_node_in_tool_context.
func runNodeInToolContext(ctx agent.Context, node Node, toolName string, input any) (any, error) {
	fcID := ctx.FunctionCallID()
	segment := toolName
	if fcID != "" {
		segment = toolName + "@" + fcID
	}
	branch := segment
	if base := ctx.Branch(); base != "" {
		branch = base + "." + segment
	}
	opts := []RunNodeOption{WithOverrideBranch(branch), WithRaiseOnWait()}
	if fcID != "" && validateCustomRunID(fcID) == nil {
		opts = append(opts, WithRunID(fcID))
	}
	if resume := userInputResponses(ctx); resume != nil {
		opts = append(opts, func(o *runNodeOptions) { o.resumeInputs = resume })
	}

	out, err := RunNode[any](ctx, node, input, opts...)
	if err == nil {
		return out, nil
	}
	if errors.Is(err, ErrNodeInterrupted) {
		return nil, err
	}
	if cause := childFailure(err); cause != nil {
		return nil, cause
	}
	return nil, err
}

// userInputResponses returns the answers in the user's message to requests
// for input or credentials, keyed by interrupt ID, or nil when there are
// none. A node the tool runs again after it paused reads its answer from
// them: the agent that owns the call does not park as a workflow node does,
// so the runner delivers no resume inputs of its own.
func userInputResponses(ctx agent.Context) map[string]any {
	var out map[string]any
	for _, fr := range utils.FunctionResponses(utils.TurnMessage(ctx)) {
		if fr == nil || fr.ID == "" {
			continue
		}
		if fr.Name != WorkflowInputFunctionCallName && fr.Name != toolauth.RequestCredentialFunctionCallName {
			continue
		}
		if out == nil {
			out = map[string]any{}
		}
		out[fr.ID] = unwrapResponse(fr.Response)
	}
	return out
}

// childFailure returns the child's own error from a RunNode failure, which
// the scheduler wraps as a *NodeRunError around ErrNodeFailed and the
// child's error. It returns nil when err carries no such error.
func childFailure(err error) error {
	nre, ok := errors.AsType[*NodeRunError](err)
	if !ok || !errors.Is(nre.Cause, ErrNodeFailed) {
		return nil
	}
	multi, ok := nre.Cause.(interface{ Unwrap() []error })
	if !ok {
		return nil
	}
	for _, e := range multi.Unwrap() {
		if e != ErrNodeFailed {
			return e
		}
	}
	return nil
}

var (
	_ tool.Tool                = (*NodeTool)(nil)
	_ toolutils.Tool           = (*NodeTool)(nil)
	_ interface{ Node() Node } = (*NodeTool)(nil)
)
