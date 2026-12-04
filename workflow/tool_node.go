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
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/authhandler"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/plugininternal/plugincontext"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

const (
	// toolConfirmationInterruptPrefix prefixes the node path in the
	// interrupt ID of a tool node's confirmation request. Shared with
	// adk-python (workflow/utils/_workflow_hitl_utils.py,
	// confirmation_interrupt_id).
	toolConfirmationInterruptPrefix = "wf_tool_confirmation:"
	// toolAuthInterruptPrefix prefixes the node path in the interrupt ID
	// of a tool node's credential request. Shared with adk-python
	// (workflow/_tool_node.py, _TOOL_AUTH_INTERRUPT_PREFIX).
	toolAuthInterruptPrefix = "wf_auth:"
)

// ToolNode wraps a tool from the tool package.
//
// On each run it calls the tool once, with the node's input as the tool's
// arguments, between the runner's plugin tool callbacks. A call that needs the
// user's confirmation, or a credential, pauses the node, and the node runs
// again once the user answers.
type ToolNode struct {
	BaseNode
	tool tool.Tool
}

// runnableTool is the internal interface that Node uses to invoke tools.
type runnableTool interface {
	Run(ctx agent.Context, args any) (map[string]any, error)
}

// declaredTool is a tool that describes its parameters to the model.
type declaredTool interface {
	Declaration() *genai.FunctionDeclaration
}

// toolPluginManager is the part of the runner's plugin manager a tool node
// calls. It is looked up on the context rather than imported, as
// internal/llminternal does, because the plugin manager's package depends on
// this one.
type toolPluginManager interface {
	RunBeforeToolCallback(ctx agent.Context, t tool.Tool, args map[string]any) (map[string]any, error)
	RunAfterToolCallback(ctx agent.Context, t tool.Tool, args, result map[string]any, err error) (map[string]any, error)
	RunOnToolErrorCallback(ctx agent.Context, t tool.Tool, args map[string]any, err error) (map[string]any, error)
}

// newToolNodeWithSchemasTyped creates a new node wrapping a tool with explicitly provided schemas.
// If a schema is nil, it will be inferred from the corresponding generic type Input or Output.
func newToolNodeWithSchemasTyped[Input, Output any](name string, t tool.Tool, inputSchema, outputSchema *jsonschema.Schema, cfg NodeConfig) (*ToolNode, error) {
	if t == nil {
		return nil, fmt.Errorf("tool cannot be nil")
	}
	if name == "" {
		name = t.Name()
	}
	ischema, err := resolvedSchema[Input](inputSchema)
	if err != nil {
		return nil, fmt.Errorf("resolving input schema for tool %q: %w", t.Name(), err)
	}
	if ischema == nil {
		return nil, fmt.Errorf("resolved input schema for tool %q is nil", t.Name())
	}
	oschema, err := resolvedSchema[Output](outputSchema)
	if err != nil {
		return nil, fmt.Errorf("resolving output schema for tool %q: %w", t.Name(), err)
	}
	if oschema == nil {
		return nil, fmt.Errorf("resolved output schema for tool %q is nil", t.Name())
	}

	if _, ok := t.(runnableTool); !ok {
		return nil, fmt.Errorf("tool %q (type %T) is not directly runnable in workflow node", t.Name(), t)
	}

	// Tool nodes rerun on resume so that calls paused for confirmation or a
	// credential execute, as in adk-python (workflow/_tool_node.py, __init__).
	cfg.RerunOnResume = new(true)

	return &ToolNode{
		BaseNode: NewBaseNodeWithSchemas(name, t.Description(), cfg, ischema, oschema),
		tool:     t,
	}, nil
}

// NewToolNodeWithSchemas is a convenience wrapper for NewToolNodeWithSchemasTyped[any, any].
// It uses explicitly provided schemas for both input and output.
func NewToolNodeWithSchemas(t tool.Tool, inputSchema, outputSchema *jsonschema.Schema, cfg NodeConfig) (*ToolNode, error) {
	return newToolNodeWithSchemasTyped[any, any]("", t, inputSchema, outputSchema, cfg)
}

// NewToolNodeTyped creates a new node wrapping a tool using generics to
// automatically infer input and output schemas from the provided types.
func NewToolNodeTyped[Input, Output any](t tool.Tool, cfg NodeConfig) (*ToolNode, error) {
	return newToolNodeWithSchemasTyped[Input, Output]("", t, nil, nil, cfg)
}

// NewToolNode creates a new node wrapping a tool. Input and output schemas
// are inferred as 'any'.
func NewToolNode(t tool.Tool, cfg NodeConfig) (*ToolNode, error) {
	return NewToolNodeTyped[any, any](t, cfg)
}

// NewNamedToolNode creates a new node wrapping a tool with an explicit node name.
func NewNamedToolNode(name string, t tool.Tool, cfg NodeConfig) (*ToolNode, error) {
	return newToolNodeWithSchemasTyped[any, any](name, t, nil, nil, cfg)
}

// ValidateInput returns the input unchanged. Run turns it into the tool's
// arguments and validates those against the node's input schema, since a
// string or content input is read as JSON arguments, not as a value.
func (n *ToolNode) ValidateInput(in any) (any, error) {
	return in, nil
}

// toolArgs turns the node's input into the tool's arguments, as adk-python's
// _ToolNode._run_impl does: content becomes its text; a string is trimmed, a
// blank one means no arguments and one holding a JSON object is that object;
// nil means no arguments. A value that is not a map becomes the sole argument
// when the tool declares exactly one parameter, or else exactly one required
// parameter. The required parameters still missing are then filled from
// session state, when it holds a value under the parameter's name.
func (n *ToolNode) toolArgs(ctx agent.Context, input any) (map[string]any, error) {
	switch c := input.(type) {
	case *genai.Content:
		input = contentText(c)
	case genai.Content:
		input = contentText(&c)
	}

	switch v := input.(type) {
	case string:
		s := strings.TrimSpace(v)
		input = s
		if s == "" {
			input = nil
		} else {
			var parsed any
			if json.Unmarshal([]byte(s), &parsed) == nil {
				if m, ok := parsed.(map[string]any); ok {
					input = m
				}
			}
		}
	case nil, map[string]any:
	default:
		// A struct is the counterpart of a pydantic model, which adk-python
		// dumps to a dict.
		if b, err := json.Marshal(v); err == nil {
			var m map[string]any
			if json.Unmarshal(b, &m) == nil && m != nil {
				input = m
			}
		}
	}

	allParams, requiredParams := declaredParams(n.tool)
	var args map[string]any
	switch v := input.(type) {
	case nil:
		args = map[string]any{}
	case map[string]any:
		args = maps.Clone(v)
		if args == nil {
			args = map[string]any{}
		}
	default:
		switch {
		case len(allParams) == 1:
			args = map[string]any{allParams[0]: v}
		case len(requiredParams) == 1:
			args = map[string]any{requiredParams[0]: v}
		default:
			return nil, fmt.Errorf("%w for node %q: The input to ToolNode must be a dictionary of tool arguments or nil, but got %T", ErrInputValidation, n.Name(), v)
		}
	}

	if state := ctx.State(); state != nil {
		for _, name := range requiredParams {
			if _, ok := args[name]; ok {
				continue
			}
			if v, err := state.Get(name); err == nil {
				args[name] = v
			}
		}
	}

	validated, err := defaultValidateInput(args, n.InputSchema())
	if err != nil {
		return nil, fmt.Errorf("%w for node %q: converting input for tool %q: %w", ErrInputValidation, n.Name(), n.tool.Name(), err)
	}
	m, ok := validated.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%w for node %q: converting input for tool %q: got %T, want a map of arguments", ErrInputValidation, n.Name(), n.tool.Name(), validated)
	}
	return m, nil
}

// contentText returns the text of c's non-thought parts, joined.
func contentText(c *genai.Content) string {
	if c == nil {
		return ""
	}
	var sb strings.Builder
	for _, p := range c.Parts {
		if p != nil && p.Text != "" && !p.Thought {
			sb.WriteString(p.Text)
		}
	}
	return sb.String()
}

// declaredParams returns the names of all the parameters t declares, sorted,
// and of its required ones, in declaration order. Both are empty for a tool
// with no declaration.
func declaredParams(t tool.Tool) (all, required []string) {
	d, ok := t.(declaredTool)
	if !ok {
		return nil, nil
	}
	decl := d.Declaration()
	if decl == nil {
		return nil, nil
	}
	var schema any
	switch {
	case decl.ParametersJsonSchema != nil:
		schema = decl.ParametersJsonSchema
	case decl.Parameters != nil:
		schema = decl.Parameters
	default:
		return nil, nil
	}
	b, err := json.Marshal(schema)
	if err != nil {
		return nil, nil
	}
	var params struct {
		Properties map[string]json.RawMessage `json:"properties"`
		Required   []string                   `json:"required"`
	}
	if json.Unmarshal(b, &params) != nil {
		return nil, nil
	}
	return slices.Sorted(maps.Keys(params.Properties)), params.Required
}

// toolCallOutcome is how a tool call ended: with a response (possibly nil), or
// paused on a confirmation request or a credential request.
type toolCallOutcome struct {
	response     map[string]any
	confirmation *session.RequestInput
	auth         *toolauth.Config
}

// runToolWithPluginCallbacks runs the tool between the runner's plugin tool
// callbacks, as adk-python's _ToolNode._run_tool_with_plugin_callbacks does: a
// before-tool callback may answer the call instead of the tool, an
// on-tool-error callback may answer a failed call, and an after-tool callback
// may replace the result. Agent-level tool callbacks do not apply because no
// agent owns a tool node.
//
// A call waiting for confirmation or a credential skips the after-tool
// callback. A rejected call answers with an error that the after-tool
// callback still sees. A canceled call runs no callback after the tool.
func (n *ToolNode) runToolWithPluginCallbacks(ctx, toolCtx agent.Context, args map[string]any) (toolCallOutcome, error) {
	pm, _ := toolCtx.Value(plugincontext.PluginManagerCtxKey).(toolPluginManager)
	var response map[string]any
	if pm != nil {
		r, err := pm.RunBeforeToolCallback(toolCtx, n.tool, args)
		if err != nil {
			return toolCallOutcome{}, err
		}
		response = r
	}
	if response == nil {
		r, err := n.tool.(runnableTool).Run(toolCtx, args)
		actions := toolCtx.Actions()
		callID := toolCtx.FunctionCallID()
		// A Go tool answers a call it holds back for confirmation with these
		// errors, where adk-python's confirmation gate answers with an error
		// response (tools/_confirmation_utils.py, apply_confirmation_gate).
		if errors.Is(err, tool.ErrConfirmationRequired) || errors.Is(err, tool.ErrConfirmationRejected) {
			r, err = map[string]any{"error": err.Error()}, nil
		}
		switch {
		case err != nil && ctx.Err() != nil:
			// A canceled call is not a tool failure for the callbacks to
			// answer: adk-python's handler catches Exception, which
			// asyncio.CancelledError is not.
			return toolCallOutcome{}, fmt.Errorf("tool %q execution failed: %w", n.tool.Name(), err)
		case err != nil:
			// The failure is the call's result, so a confirmation or
			// credential the tool asked for before failing is dropped rather
			// than left pending.
			delete(actions.RequestedToolConfirmations, callID)
			delete(actions.RequestedAuthConfigs, callID)
			var cbResp map[string]any
			var cbErr error
			if pm != nil {
				cbResp, cbErr = pm.RunOnToolErrorCallback(toolCtx, n.tool, args, err)
			}
			if cbErr != nil {
				return toolCallOutcome{}, cbErr
			}
			if cbResp == nil {
				return toolCallOutcome{}, fmt.Errorf("tool %q execution failed: %w", n.tool.Name(), err)
			}
			response = cbResp
		default:
			if req := n.takeRequestedConfirmation(ctx, actions, callID, args); req != nil {
				return toolCallOutcome{confirmation: req}, nil
			}
			if cfg, ok := actions.RequestedAuthConfigs[callID]; ok {
				delete(actions.RequestedAuthConfigs, callID)
				return toolCallOutcome{auth: &cfg}, nil
			}
			response = r
		}
	}
	if pm != nil {
		altered, err := pm.RunAfterToolCallback(toolCtx, n.tool, args, response, nil)
		if err != nil {
			return toolCallOutcome{}, err
		}
		if altered != nil {
			response = altered
		}
	}
	return toolCallOutcome{response: response}, nil
}

// takeRequestedConfirmation turns a confirmation requested for this call,
// by the tool or by its confirmation gate, into the request to send the user.
// Once the user answers, the node runs again with the answer as the tool's
// confirmation.
func (n *ToolNode) takeRequestedConfirmation(ctx agent.Context, actions *session.EventActions, callID string, args map[string]any) *session.RequestInput {
	requested, ok := actions.RequestedToolConfirmations[callID]
	if !ok {
		return nil
	}
	delete(actions.RequestedToolConfirmations, callID)
	payload := map[string]any{"tool_name": n.tool.Name(), "args": args}
	if requested.Payload != nil {
		payload["confirmation_payload"] = requested.Payload
	}
	message := requested.Hint
	if message == "" {
		message = fmt.Sprintf("Please approve or reject the tool call %s().", n.tool.Name())
	}
	return &session.RequestInput{
		InterruptID:    n.interruptID(ctx, toolConfirmationInterruptPrefix),
		Message:        message,
		Payload:        payload,
		ResponseSchema: toolConfirmationSchema(),
	}
}

// interruptID returns the interrupt ID of this node run's request: prefix
// followed by the node's path.
func (n *ToolNode) interruptID(ctx agent.Context, prefix string) string {
	path := ctx.Path()
	if path == "" {
		path = n.Name()
	}
	return prefix + path
}

// resumedInput returns the user's answer to this node run's request whose
// interrupt ID starts with prefix, and that ID.
//
// Workflow.Resume runs the nodes of a top-level workflow without the
// workflow's own path segment, which Run gives them (see graphHistoryEvent),
// so a request made in Run carries a longer path than the run answering it.
// The answer is then found under the ID of an earlier request whose path ends
// with this run's path.
func (n *ToolNode) resumedInput(ctx agent.Context, prefix string) (answer any, interruptID string, ok bool) {
	id := n.interruptID(ctx, prefix)
	if v, ok := ctx.ResumedInput(id); ok {
		return v, id, true
	}
	sess := ctx.Session()
	if sess == nil || sess.Events() == nil {
		return nil, "", false
	}
	suffix := "/" + strings.TrimPrefix(id, prefix)
	for ev := range sess.Events().All() {
		if ev == nil || ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			fc := p.FunctionCall
			if fc == nil || !strings.HasPrefix(fc.ID, prefix) || !strings.HasSuffix(fc.ID, suffix) {
				continue
			}
			if v, ok := ctx.ResumedInput(fc.ID); ok {
				return v, fc.ID, true
			}
		}
	}
	return nil, "", false
}

// toolConfirmationSchema is the JSON schema of the user's answer to a
// confirmation request: a toolconfirmation.ToolConfirmation, every field of
// which may be left out.
func toolConfirmationSchema() *jsonschema.Schema {
	return &jsonschema.Schema{
		Title: "ToolConfirmation",
		Type:  "object",
		Properties: map[string]*jsonschema.Schema{
			"hint":      {Type: "string"},
			"confirmed": {Type: "boolean"},
			"payload":   {},
		},
	}
}

// resumedConfirmation returns the user's answer to this node run's
// confirmation request, or nil when the run is not answering one.
func (n *ToolNode) resumedConfirmation(ctx agent.Context) (*toolconfirmation.ToolConfirmation, error) {
	resp, _, ok := n.resumedInput(ctx, toolConfirmationInterruptPrefix)
	if !ok || resp == nil {
		return nil, nil
	}
	return parseToolConfirmation(resp)
}

// parseToolConfirmation parses the user's answer to a confirmation request, as
// adk-python's parse_tool_confirmation does. Fields set to null are left out,
// and an answer of the single key "response" holds the confirmation as a JSON
// string.
func parseToolConfirmation(resp any) (*toolconfirmation.ToolConfirmation, error) {
	m, ok := resp.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("a tool confirmation response must be a ToolConfirmation payload, but got %T", resp)
	}
	var data []byte
	if s, ok := m["response"].(string); ok && len(m) == 1 {
		data = []byte(s)
	} else {
		fields := make(map[string]any, len(m))
		for k, v := range m {
			if v != nil {
				fields[k] = v
			}
		}
		b, err := json.Marshal(fields)
		if err != nil {
			return nil, fmt.Errorf("invalid tool confirmation response: %w", err)
		}
		data = b
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var tc toolconfirmation.ToolConfirmation
	if err := dec.Decode(&tc); err != nil {
		return nil, fmt.Errorf("invalid tool confirmation response: %w", err)
	}
	return &tc, nil
}

// applyAuthResume stores the credential the user supplied in answer to this
// node run's credential request, so the tool finds it when it runs, as
// adk-python's _ToolNode._apply_auth_resume does. adk-python prefers the auth
// config the tool itself carries; a Go tool exposes none, so the config is the
// one the request sent, read from the session's events.
func (n *ToolNode) applyAuthResume(ctx agent.Context) error {
	resp, interruptID, ok := n.resumedInput(ctx, toolAuthInterruptPrefix)
	if !ok || resp == nil {
		return nil
	}
	sess := ctx.Session()
	var cfg *toolauth.Config
	if sess != nil {
		cfg = requestedAuthConfig(sess.Events(), interruptID)
	}
	if cfg == nil {
		return fmt.Errorf("cannot resume auth for tool node %s: no auth config found for interrupt %s", ctx.Path(), interruptID)
	}
	answer := authAnswer(cfg, resp)
	if answer == nil {
		return fmt.Errorf("%s (tool node %s, got %T)", malformedAuthResponse, ctx.Path(), resp)
	}
	// Like the agent flow, the credential goes into the session's state
	// directly rather than through an event, so it is never persisted or
	// streamed.
	if _, err := authhandler.StoreAuthResponse(sess.State(), cfg, answer); err != nil {
		return fmt.Errorf("%s (tool node %s): %w", malformedAuthResponse, ctx.Path(), err)
	}
	return nil
}

// malformedAuthResponse is adk-python's message for an answer to a credential
// request that carries no credential (workflow/utils/_workflow_hitl_utils.py,
// process_auth_resume).
const malformedAuthResponse = "The auth response is malformed or does not carry back the state generated for this auth request. " +
	"Return the auth config from the credential request with the authorization result filled in."

// requestedAuthConfig returns the auth config of the last
// adk_request_credential call with ID interruptID in events, or nil.
func requestedAuthConfig(events session.Events, interruptID string) *toolauth.Config {
	if events == nil {
		return nil
	}
	var cfg *toolauth.Config
	for ev := range events.All() {
		if ev == nil || ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			fc := p.FunctionCall
			if fc == nil || fc.ID != interruptID || fc.Name != toolauth.RequestCredentialFunctionCallName {
				continue
			}
			if args, err := converters.FromMapStructure[toolauth.ToolArguments](fc.Args); err == nil {
				cfg = &args.AuthConfig
			}
		}
	}
	return cfg
}

// authAnswer returns the user's answer to a credential request as the map
// authhandler.StoreAuthResponse reads, or nil. A bare string or number answers
// a request for an API key with that key, as in adk-python
// (auth/_auth_resume.py, _build_credential_from_value).
func authAnswer(cfg *toolauth.Config, resp any) map[string]any {
	if m, ok := resp.(map[string]any); ok {
		return m
	}
	if raw := cfg.RawAuthCredential; raw == nil || raw.AuthType != toolauth.CredentialTypeAPIKey {
		return nil
	}
	var key string
	switch v := resp.(type) {
	case string:
		key = v
	case float64:
		key = strconv.FormatFloat(v, 'f', -1, 64)
	case int:
		key = strconv.Itoa(v)
	case int64:
		key = strconv.FormatInt(v, 10)
	default:
		return nil
	}
	return map[string]any{"authType": string(toolauth.CredentialTypeAPIKey), "apiKey": key}
}

// newAuthRequestEvent returns the event asking the user for the credential cfg
// describes: an adk_request_credential call whose ID is interruptID, as
// adk-python's create_auth_request_event builds.
func newAuthRequestEvent(ctx agent.Context, cfg *toolauth.Config, interruptID string) (*session.Event, error) {
	args, err := converters.ToMapStructure(toolauth.ToolArguments{FunctionCallID: interruptID, AuthConfig: *cfg})
	if err != nil {
		return nil, fmt.Errorf("encode %s args: %w", toolauth.RequestCredentialFunctionCallName, err)
	}
	args["message"] = authRequestMessage(cfg)
	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.LLMResponse = model.LLMResponse{
		Content: &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{{
				FunctionCall: &genai.FunctionCall{
					ID:   interruptID,
					Name: toolauth.RequestCredentialFunctionCallName,
					Args: args,
				},
			}},
		},
	}
	ev.LongRunningToolIDs = []string{interruptID}
	if a := ctx.Agent(); a != nil {
		ev.Author = a.Name()
	}
	ev.Branch = ctx.Branch()
	return ev, nil
}

// authRequestMessage describes the credential cfg asks for, for the client to
// show the user.
func authRequestMessage(cfg *toolauth.Config) string {
	raw := cfg.RawAuthCredential
	if raw == nil {
		return "Please provide your authentication credentials."
	}
	switch raw.AuthType {
	case toolauth.CredentialTypeAPIKey:
		name := cfg.AuthScheme.Name
		if name == "" {
			name = "API key"
		}
		return fmt.Sprintf("Please provide your API key for %s.", name)
	case toolauth.CredentialTypeOAuth2, toolauth.CredentialTypeOpenIDConnect:
		return "Please complete the authentication flow."
	}
	return "Please provide your authentication credentials."
}

// ValidateOutput validates the tool output against the node's output
// schema, adding a FunctionTool-specific fallback on top of the default
// behavior: when the output is a map of shape {"result": X} that fails
// direct schema validation, it retries against the unwrapped "result"
// value and, on success, returns that unwrapped value.
//
// This override is the home for the {"result": X} convention because it
// is tool-specific; making it a general default could mask genuine
// validation errors in other node types.
func (n *ToolNode) ValidateOutput(out any) (any, error) {
	schema := n.OutputSchema()
	if schema == nil {
		return out, nil
	}
	// Try standard validation first.
	if validated, err := defaultValidateOutput(out, schema); err == nil {
		return validated, nil
	}
	// Fallback: unwrap {"result": X} (FunctionTool convention).
	if m, ok := out.(map[string]any); ok {
		if val, ok := m["result"]; ok {
			if validated, err := defaultValidateOutput(val, schema); err == nil {
				return validated, nil
			}
		}
	}
	// Both attempts failed: return the error from validating the
	// original output, not the one from the {"result": X} fallback,
	// so the caller sees the actual schema mismatch.
	return defaultValidateOutput(out, schema)
}

// Run implements the Node interface and executes the tool.
func (n *ToolNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		callID := platform.NewUUID(ctx)

		args, err := n.toolArgs(ctx, input)
		if err != nil {
			yield(nil, err)
			return
		}

		// The answers are applied before any callback runs, so the callbacks
		// see them, and outside the tool's error handling, so a malformed
		// answer is not reported as a tool failure.
		confirmation, err := n.resumedConfirmation(ctx)
		if err != nil {
			yield(nil, err)
			return
		}
		if err := n.applyAuthResume(ctx); err != nil {
			yield(nil, err)
			return
		}

		eventActions := &session.EventActions{StateDelta: make(map[string]any), ArtifactDelta: make(map[string]int64)}
		toolCtx := agent.NewToolContext(ctx, callID, eventActions, confirmation)

		outcome, err := n.runToolWithPluginCallbacks(ctx, toolCtx, args)
		if err != nil {
			yield(nil, err)
			return
		}

		var event *session.Event
		switch {
		case outcome.confirmation != nil:
			event = NewRequestInputEvent(ctx, *outcome.confirmation)
		case outcome.auth != nil:
			event, err = newAuthRequestEvent(ctx, outcome.auth, n.interruptID(ctx, toolAuthInterruptPrefix))
			if err != nil {
				yield(nil, err)
				return
			}
		default:
			event = session.NewEvent(ctx, ctx.InvocationID())
			if outcome.response != nil {
				event.Output = outcome.response
			}
		}
		// What the tool recorded on its actions rides on the event the node
		// emits. A pending request was taken off them above.
		event.Actions = *eventActions
		// Compaction is the framework's to write, not the tool's: see
		// session.EventActions.Compaction.
		event.Actions.Compaction = nil

		yield(event, nil)
	}
}

// resolvedSchema is a helper to infer schema from type T.
func resolvedSchema[T any](override *jsonschema.Schema) (*jsonschema.Resolved, error) {
	if override != nil {
		return override.Resolve(nil)
	}
	schema, err := jsonschema.For[T](nil)
	if err != nil {
		return nil, err
	}
	return schema.Resolve(nil)
}
