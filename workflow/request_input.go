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
	"github.com/google/uuid"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

// WorkflowInputFunctionCallName is the FunctionCall name carried on
// a request event so the agent runtime's generic FunctionResponse-
// by-ID dispatch can route the user's follow-up reply back to the
// workflow agent that issued the request. Mirrors
// toolconfirmation.FunctionCallName.
//
// This is a wire-format identifier shared with other ADK runtimes
// and must not be changed without coordinated updates across them;
// a session recorded by one runtime must round-trip through any
// other runtime's resume dispatch.
const WorkflowInputFunctionCallName = "adk_request_input"

// ResponseSchemaArg is the key of the adk_request_input call's arguments that
// holds the JSON schema the answer must conform to, or nil when the request
// has none. It is the key the other ADK runtimes write, so a session recorded
// by one runtime is read by another. Sessions that released versions of adk-go
// recorded hold the schema under "responseSchema" instead, and every reader
// of these arguments accepts both.
const ResponseSchemaArg = "response_schema"

// NewRequestInputEvent constructs a session.Event that asks the
// surrounding workflow to pause and surface a human-input prompt.
// A node yields the returned event and then exits its iter.Seq2;
// the scheduler observes Event.RequestedInput and transitions the
// node to NodeWaiting.
//
// The event also carries a synthesized FunctionCall part with name
// WorkflowInputFunctionCallName and ID equal to req.InterruptID,
// plus req.InterruptID in LongRunningToolIDs. This shape makes
// Event.IsFinalResponse() return true so the surrounding agent
// loop terminates after the request is yielded, and lets the
// generic FunctionResponse-by-ID dispatch route the human's reply
// back to the workflow agent that issued the request.
//
// Prefer a unique InterruptID per request. If req.InterruptID is
// empty, [platform.NewUUID] generates one using the provider on ctx,
// so hosts can control the correlation key in NodeState.Interrupts.
// If the provider returns an empty string, a random UUID is used, so
// the key is never empty.
// You may also build a readable-but-unique ID (a stable prefix plus a
// UUID). Avoid a fixed literal that recurs across separate runs in the
// same session: clients such as the Dev UI track answered requests by
// this ID and will not re-prompt for one already resolved earlier in
// the session (see session.RequestInput.InterruptID).
//
// The call's arguments are interruptId, message, payload and
// ResponseSchemaArg, all four always present: message is nil when
// req.Message is empty, and the schema is nil when req.ResponseSchema is nil.
// The same arguments are stored in the session, so a schema in them is a
// *jsonschema.Schema until a session service encodes it, and a map after.
//
// Example:
//
//	func (n *MyNode) Run(ctx agent.Context, input any) iter.Seq2[*session.Event, error] {
//	    return func(yield func(*session.Event, error) bool) {
//	        yield(workflow.NewRequestInputEvent(ctx, session.RequestInput{
//	            InterruptID: "human_review-" + platform.NewUUID(ctx),
//	            Message:     "Please review this draft.",
//	            Payload:     draft,
//	        }), nil)
//	    }
//	}
func NewRequestInputEvent(ctx agent.InvocationContext, req session.RequestInput) *session.Event {
	if req.InterruptID == "" {
		req.InterruptID = platform.NewUUID(ctx)
		if req.InterruptID == "" {
			// The scheduler ignores an empty ID, so the node would
			// not pause for input.
			req.InterruptID = uuid.NewString()
		}
	}

	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.RequestedInput = &req

	// Synthesize the FunctionCall part so generic
	// FunctionResponse-by-ID dispatch can route the human's reply
	// back to this agent on the follow-up turn. Args mirror the
	// RequestInput fields so a client that does not parse the
	// dedicated RequestedInput field can still display the prompt
	// from the args alone.
	args := map[string]any{
		"interruptId": req.InterruptID,
		"message":     nil,
		"payload":     req.Payload,
	}
	if req.Message != "" {
		args["message"] = req.Message
	}
	// The key is always present, and nil without a schema. A nil
	// *jsonschema.Schema in an any is not nil, so it is spelled out.
	args[ResponseSchemaArg] = nil
	if req.ResponseSchema != nil {
		args[ResponseSchemaArg] = req.ResponseSchema
	}
	ev.LLMResponse = model.LLMResponse{
		Content: &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{{
				FunctionCall: &genai.FunctionCall{
					ID:   req.InterruptID,
					Name: WorkflowInputFunctionCallName,
					Args: args,
				},
			}},
		},
	}
	ev.LongRunningToolIDs = []string{req.InterruptID}

	if a := ctx.Agent(); a != nil {
		ev.Author = a.Name()
	}
	ev.Branch = ctx.Branch()

	return ev
}

// ResumeOrRequestInput collapses the re-entry HITL pattern (see
// NodeConfig.RerunOnResume) into one call: it returns the human's reply
// if the node is being re-run after the answer, otherwise it emits a
// RequestInput and returns ErrNodeInterrupted so the caller can pause.
// req.InterruptID is the shared key for the request and the resume
// lookup. An emit failure is returned in place of ErrNodeInterrupted.
// See examples/workflow/hitl_rerun for usage.
func ResumeOrRequestInput(ctx agent.Context, emit func(*session.Event) error, req session.RequestInput) (any, error) {
	if reply, ok := ctx.ResumedInput(req.InterruptID); ok {
		return reply, nil
	}
	if err := emit(NewRequestInputEvent(ctx, req)); err != nil {
		return nil, err
	}
	return nil, ErrNodeInterrupted
}
