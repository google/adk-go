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

package llminternal

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"log"
	"maps"
	"runtime/debug"
	"slices"
	"strings"
	"time"

	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/adkcontext"
	"google.golang.org/adk/v2/internal/agent/parentmap"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/plugininternal/plugincontext"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/telemetry/genaiprovider"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// ErrModelNotConfigured is returned when the model is not configured.
var ErrModelNotConfigured = errors.New("model not configured; ensure Model is set in llmagent.Config")

type BeforeModelCallback func(ctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error)

type AfterModelCallback func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error)

type OnModelErrorCallback func(ctx agent.Context, llmRequest *model.LLMRequest, llmResponseError error) (*model.LLMResponse, error)

type BeforeToolCallback func(ctx agent.Context, tool tool.Tool, args map[string]any) (map[string]any, error)

type AfterToolCallback func(ctx agent.Context, tool tool.Tool, args, result map[string]any, err error) (map[string]any, error)

type OnToolErrorCallback func(ctx agent.Context, tool tool.Tool, args map[string]any, err error) (map[string]any, error)

// Flow is a base implementation of the agent flow.
type Flow struct {
	Model model.LLM

	Tools                 []tool.Tool
	RequestProcessors     []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]
	ResponseProcessors    []func(ctx agent.InvocationContext, req *model.LLMRequest, resp *model.LLMResponse) error
	BeforeModelCallbacks  []BeforeModelCallback
	AfterModelCallbacks   []AfterModelCallback
	OnModelErrorCallbacks []OnModelErrorCallback
	BeforeToolCallbacks   []BeforeToolCallback
	AfterToolCallbacks    []AfterToolCallback
	OnToolErrorCallbacks  []OnToolErrorCallback

	// reconnect bounds RunLive's reconnect attempts. Nil means the defaults;
	// only tests set it, to shrink the delays.
	reconnect *liveReconnectPolicy
}

var (
	DefaultRequestProcessors = []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
		basicRequestProcessor,
		toolProcessor,
		authPreprocessor,
		RequestConfirmationRequestProcessor,
		instructionsRequestProcessor,
		identityRequestProcessor,
		// Compaction must run before contentsRequestProcessor so a summary it
		// appends is reflected in the history assembled for this very request.
		CompactionRequestProcessor,
		ContentsRequestProcessor,
		// The same position as in adk-python's single flow. The model fingerprints
		// the finished request when it is called, so processors after this one
		// still count towards the cached prefix.
		ContextCacheRequestProcessor,
		// Some implementations of NL Planning mark planning contents as thoughts in the post processor.
		// Since these need to be unmarked, NL Planning should be after contentsRequestProcessor.
		nlPlanningRequestProcessor,
		// Code execution should be after contentsRequestProcessor as it mutates the contents
		// to optimize data files.
		codeExecutionRequestProcessor,
		outputSchemaRequestProcessor,
		AgentTransferRequestProcessor,
		removeDisplayNameIfExists,
	}
	DefaultResponseProcessors = []func(ctx agent.InvocationContext, req *model.LLMRequest, resp *model.LLMResponse) error{
		nlPlanningResponseProcessor,
		codeExecutionResponseProcessor,
	}
)

// maxConsecutiveThoughtOnlyTurns bounds how many thought-only ("thinking")
// turns in a row the flow accepts before giving up, so the model is re-called
// at most maxConsecutiveThoughtOnlyTurns-1 times waiting for an answer. A model
// that keeps emitting thoughts without ever surfacing an answer would otherwise
// spin forever, appending an event per turn and re-sending an ever-growing
// history. Any turn that is not a final response resets the count.
//
// This is a safety net against a degenerate model, not a tuning knob: it is
// deliberately not configurable, because a caller has no basis for choosing a
// value. It is set high on purpose. A bound that is too low never requests an
// answer the model was about to give, which is worse than a few wasted calls
// before a degenerate model is cut off.
const maxConsecutiveThoughtOnlyTurns = 10

func (f *Flow) Run(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		thoughtOnlyTurns := 0
		for {
			var lastEvent *session.Event
			for ev, err := range f.runOneStep(ctx) {
				if err != nil {
					yield(nil, err)
					return
				}
				// forward the event first.
				if !yield(ev, nil) {
					return
				}
				lastEvent = ev
			}
			if lastEvent == nil {
				return
			}
			if lastEvent.IsFinalResponse() {
				// A thought-only ("thinking") turn reports as final but has no
				// answer; don't stop on it — call the model again. Give up once
				// the model has produced only thoughts too many times in a row,
				// leaving the last thinking event as the result.
				if !isThoughtOnlyTurn(lastEvent) {
					return
				}
				thoughtOnlyTurns++
				if thoughtOnlyTurns >= maxConsecutiveThoughtOnlyTurns {
					log.Printf("adk: model %q produced %d consecutive thought-only turns without an answer (limit %d) for agent %q (invocation %q); giving up and returning the last thinking event", //nolint:forbidigo // pre-slog call site
						f.Model.Name(), thoughtOnlyTurns, maxConsecutiveThoughtOnlyTurns, ctx.Agent().Name(), ctx.InvocationID())
					return
				}
			} else {
				thoughtOnlyTurns = 0
			}
			if lastEvent.LLMResponse.Partial {
				// The last event is a partial streaming response. The realistic cause
				// is a producer that ends a stream without a terminal aggregate (e.g.,
				// an a2a peer whose stream ends on an appended artifact chunk with no
				// terminal status). The turn was truncated, not completed, which is
				// not expected, so we log a warning and return instead of looping again.
				log.Printf("adk: agent %q (invocation %q): step ended on a partial event from %q; the producer did not close its stream with an aggregated final event, so the turn will not appear in session history", //nolint:forbidigo // pre-slog call site
					ctx.Agent().Name(), ctx.InvocationID(), lastEvent.Author)
				return
			}
		}
	}
}

// isThoughtOnlyTurn reports whether ev is a completed (non-partial) model turn
// whose parts are all model "thinking" (Thought) parts — no surfaced answer.
// Thought signatures ride on substantive parts (text, function calls), which
// are not Thought, so any such part makes the turn non-thought-only.
func isThoughtOnlyTurn(ev *session.Event) bool {
	if ev == nil || ev.LLMResponse.Partial {
		return false
	}
	content := ev.LLMResponse.Content
	if content == nil || len(content.Parts) == 0 {
		return false
	}
	for _, p := range content.Parts {
		if p != nil && !p.Thought {
			return false
		}
	}
	return true
}

// agentName returns the name of the invocation's agent, or "" without one.
func agentName(ctx agent.InvocationContext) string {
	if ctx == nil || ctx.Agent() == nil {
		return ""
	}
	return ctx.Agent().Name()
}

// stampAgentNameLabel records the name of the invocation's agent in
// req.Config.Labels under model.AgentNameLabel, so that billing reports can
// be split per agent, as adk-python's call_llm_async does
// (flows/llm_flows/core/_model_call.py). The name is used as it is, without
// sanitizing, as in adk-python. It keeps a value already set under the key.
// Neither the config nor the labels map found in the request is ever
// modified: the label is added to a copy of the map, set on a shallow copy of
// the config (a new config when req.Config is nil), and that copy replaces
// req.Config, because a before-model callback may have attached a config or
// map it shares with other invocations. Without an agent it does nothing.
func stampAgentNameLabel(ctx agent.InvocationContext, req *model.LLMRequest) {
	name := agentName(ctx)
	if name == "" {
		return
	}
	var cfg genai.GenerateContentConfig
	if req.Config != nil {
		if _, ok := req.Config.Labels[model.AgentNameLabel]; ok {
			return
		}
		cfg = *req.Config
	}
	labels := maps.Clone(cfg.Labels)
	if labels == nil {
		labels = make(map[string]string, 1)
	}
	labels[model.AgentNameLabel] = name
	cfg.Labels = labels
	req.Config = &cfg
}

func (f *Flow) runOneStep(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		if f.Model == nil {
			yield(nil, fmt.Errorf("agent %q: %w", ctx.Agent().Name(), ErrModelNotConfigured))
			return
		}

		req := &model.LLMRequest{
			Model: f.Model.Name(),
		}

		// Preprocess before calling the LLM.
		preprocessYieldedFinalResponse := false
		for ev, err := range f.preprocess(ctx, req) {
			if err != nil {
				yield(nil, err)
				return
			}
			if ev != nil {
				if len(utils.FunctionResponses(ev.Content)) > 0 && ev.IsFinalResponse() {
					preprocessYieldedFinalResponse = true
				}
				if !yield(ev, nil) {
					return
				}
			}
		}
		// A preprocessor can run a tool itself, such as a call resumed after
		// confirmation. When that tool's response is final, because the tool
		// set SkipSummarization, the turn ends there, as it does when the tool
		// runs after a model call; calling the model now would summarize what
		// the tool asked to be the answer. adk-python stops on the same
		// condition (base_llm_flow.py).
		if ctx.Ended() || preprocessYieldedFinalResponse {
			return
		}
		// Create event to pass to callback state delta
		stateDelta := make(map[string]any)
		artifactDelta := make(map[string]int64)
		// Calls the LLM.
		for resp, err := range f.callLLM(ctx, req, stateDelta, artifactDelta) {
			if err != nil {
				yield(nil, err)
				return
			}
			if err := f.postprocess(ctx, req, resp); err != nil {
				yield(nil, err)
				return
			}
			// Skip the model response event if it carries no content, error code,
			// interruption or grounding metadata.
			// This is needed for the code executor to trigger another loop according to
			// adk-python src/google/adk/flows/llm_flows/base_llm_flow.py BaseLlmFlow._postprocess_async.
			if resp.Content == nil && resp.ErrorCode == "" && !resp.Interrupted && resp.GroundingMetadata == nil {
				resp.dropped = true
				continue
			}

			// TODO: temporarily convert
			tools := make(map[string]tool.Tool)
			for k, v := range req.Tools {
				tool, ok := v.(tool.Tool)
				if !ok {
					if !yield(nil, fmt.Errorf("unexpected tool type %T for tool %v", v, k)) {
						return
					}
					continue
				}
				tools[k] = tool
			}

			// Build the event and yield.
			modelResponseEvent := f.finalizeModelResponseEvent(ctx, resp, tools, stateDelta, artifactDelta)
			if !yield(modelResponseEvent, nil) {
				return
			}

			if resp.Partial {
				continue
			}
			// Handle function calls.

			ev, err := f.handleFunctionCalls(ctx, tools, resp.LLMResponse, nil)
			if err != nil {
				yield(nil, err)
				return
			}
			if ev == nil {
				// nothing to yield/process.
				continue
			}

			toolConfirmationEvent := generateRequestConfirmationEvent(ctx, modelResponseEvent, ev)

			// Yield function responses before confirmation and credential requests
			// so consumers that pause for the user still persist completed tool
			// results.
			if !yieldWithAuthRequest(ctx, ev, yield) {
				return
			}

			if toolConfirmationEvent != nil {
				if !yield(toolConfirmationEvent, nil) {
					return
				}
			}

			// If the model response is structured, yield it as a final model response event.
			outputSchemaResponse, err := retrieveStructuredModelResponse(ev)
			if err != nil {
				yield(nil, err)
				return
			}
			if outputSchemaResponse != "" {
				if !yield(createFinalModelResponseEvent(ctx, outputSchemaResponse), nil) {
					return
				}
			}
			// Actually handle "transfer_to_agent" tool. The function call sets the ev.Actions.TransferToAgent field.
			// We are following python's execution flow which is
			//   BaseLlmFlow._postprocess_async
			//    -> _postprocess_handle_function_calls_async
			// TODO(hakim): figure out why this isn't handled by the runner.
			if ev.Actions.TransferToAgent == "" {
				return
			}
			nextAgent := f.agentToRun(ctx, ev.Actions.TransferToAgent)
			if nextAgent == nil {
				yield(nil, fmt.Errorf("failed to find agent: %s", ev.Actions.TransferToAgent))
				return
			}
			type nodeRunner interface {
				RunNode(ctx agent.Context, nodeInput any) iter.Seq2[*session.Event, error]
			}
			var nextStream iter.Seq2[*session.Event, error]
			if nr, ok := nextAgent.(nodeRunner); ok {
				nextStream = nr.RunNode(agent.Promote(ctx), nil)
			} else {
				nextStream = nextAgent.Run(ctx)
			}
			for ev, err := range nextStream {
				if !yield(ev, err) || err != nil { // forward
					return
				}
			}
		}
	}
}

func (f *Flow) preprocess(ctx agent.InvocationContext, req *model.LLMRequest) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		// apply request processor functions to the request in the configured order.
		for _, processor := range f.RequestProcessors {
			for ev, err := range processor(ctx, req, f) {
				if err != nil {
					yield(nil, err)
					return
				}
				if ev != nil && !yield(ev, nil) {
					return
				}
			}
		}

		if err := toolPreprocess(ctx, req, f.Tools); err != nil {
			yield(nil, err)
			return
		}
		if err := toolsetPreprocess(ctx, req); err != nil {
			yield(nil, err)
			return
		}
	}
}

// toolPreprocess runs tool preprocess on the given request
// If a tool set is encountered, it's expanded recursively in DFS fashion.
// TODO: check need/feasibility of running this concurrently.
func toolPreprocess(ctx agent.InvocationContext, req *model.LLMRequest, tools []tool.Tool) error {
	for _, t := range tools {
		requestProcessor, ok := t.(toolinternal.RequestProcessor)
		if !ok {
			return fmt.Errorf("tool %q does not implement RequestProcessor() method", t.Name())
		}
		// TODO: how to prevent mutation on this?
		toolCtx := agent.NewToolContext(ctx, "", &session.EventActions{}, nil)
		if err := requestProcessor.ProcessRequest(toolCtx, req); err != nil {
			return err
		}
	}
	return nil
}

func toolsetPreprocess(ctx agent.InvocationContext, req *model.LLMRequest) error {
	llmAgent, ok := ctx.Agent().(Agent)
	if !ok {
		return nil
	}
	for _, toolset := range Reveal(llmAgent).Toolsets {
		processor, ok := toolset.(toolinternal.RequestProcessor)
		if !ok {
			continue // Not all toolsets implement RequestProcessor.
		}
		toolCtx := agent.NewToolContext(ctx, "", nil, nil)
		if err := processor.ProcessRequest(toolCtx, req); err != nil {
			return fmt.Errorf("process request by toolset %q: %w", toolset.Name(), err)
		}
	}
	return nil
}

func newResponseWithEventID(ctx context.Context, resp *model.LLMResponse) *responseWithEventID {
	return &responseWithEventID{LLMResponse: resp, eventID: platform.NewUUID(ctx)}
}

func (f *Flow) callLLM(ctx agent.InvocationContext, req *model.LLMRequest, stateDelta map[string]any, artifactDelta map[string]int64) iter.Seq2[*responseWithEventID, error] {
	return func(yield func(*responseWithEventID, error) bool) {
		pluginManager := pluginManagerFromContext(ctx)
		if pluginManager != nil {
			cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
			callbackResponse, callbackErr := pluginManager.RunBeforeModelCallback(cctx, req)
			if callbackResponse != nil || callbackErr != nil {
				yield(newResponseWithEventID(ctx, callbackResponse), callbackErr)
				return
			}
		}

		for _, callback := range f.BeforeModelCallbacks {
			cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
			callbackResponse, callbackErr := callback(cctx, req)

			if callbackResponse != nil || callbackErr != nil {
				yield(newResponseWithEventID(ctx, callbackResponse), callbackErr)
				return
			}
		}

		stampAgentNameLabel(ctx, req)

		// TODO: RunLive mode when invocation_context.run_config.support_cfc is true.
		// Streaming mode comes from the invocation context's RunConfig rather than
		// the runconfig context value: agent.Run() may be invoked directly (outside
		// the runner), in which case no runconfig is stored in the Go context and
		// runconfig.FromContext returns nil (issue #586).
		useStream := false
		if rc := ctx.RunConfig(); rc != nil {
			useStream = rc.StreamingMode == agent.StreamingModeSSE
		}

		// Count this call against the invocation's budget before making it. The
		// run config is absent when an agent is run directly rather than through
		// the runner (issue #586), and that imposes no limit.
		if err := runconfig.FromContext(ctx).IncrementAndEnforceLLMCallsLimit(); err != nil {
			yield(nil, err)
			return
		}

		for resp, err := range generateContent(ctx, f.Model, req, useStream) {
			if err != nil {
				cbResp, cbErr := f.runOnModelErrorCallbacks(ctx, req, stateDelta, artifactDelta, err)
				if cbErr != nil {
					yield(nil, cbErr)
					return
				}
				if cbResp == nil {
					yield(nil, err)
					return
				}
				resp.LLMResponse = cbResp
				resp.recovered = true
				err = cbErr
			}
			// Function call ID is optional in genai API and some models do not use the field.
			// Set it in case after model callbacks use it.
			utils.PopulateClientFunctionCallID(ctx, resp.Content)

			callbackResp, callbackErr := f.runAfterModelCallbacks(ctx, resp.LLMResponse, stateDelta, artifactDelta, err)
			// TODO: check if we should stop iterator on the first error from stream or continue yielding next results.
			if callbackErr != nil {
				yield(nil, callbackErr)
				return
			}

			if callbackResp != nil {
				// generateContent decides whether the event id ends from this
				// value once yield returns, so store the emitted response on it.
				resp.LLMResponse = keepCacheMetadata(resp.LLMResponse, callbackResp)
				if !yield(resp, nil) {
					return
				}
				continue
			}

			// TODO: check if we should stop iterator on the first error from stream or continue yielding next results.
			if err != nil {
				yield(nil, err)
				return
			}

			if !yield(resp, nil) {
				return
			}
		}
	}
}

// keepCacheMetadata carries CacheMetadata from original onto replacement when
// replacement leaves it unset.
//
// CacheMetadata tracks the session's active context cache; without it, a
// callback that rewrites or fills in a reply causes the runner to delete or
// recreate the cache on the next turn. It copies replacement rather than
// mutating it, and returns replacement as is when nothing needs copying.
func keepCacheMetadata(original, replacement *model.LLMResponse) *model.LLMResponse {
	if original == nil || original.CacheMetadata == nil || replacement.CacheMetadata != nil {
		return replacement
	}
	merged := *replacement
	merged.CacheMetadata = original.CacheMetadata
	return &merged
}

// responseWithEventID pairs a response with the id of the event it belongs to.
// callLLM updates LLMResponse on callback replacements and sets recovered when
// an on-model-error callback supplies a response; runOneStep sets dropped when
// it skips an empty response. generateContent reads these fields after yield
// returns to decide whether the event id ends.
type responseWithEventID struct {
	*model.LLMResponse
	eventID   string
	recovered bool
	dropped   bool
}

// generateContent wraps the LLM call with tracing and logging.
// The generate_content span should cover only calls to LLM. Plugins and callbacks should be outside of this span.
func generateContent(ctx agent.InvocationContext, m model.LLM, req *model.LLMRequest, useStream bool) iter.Seq2[*responseWithEventID, error] {
	backend := googlellm.GetGoogleLLMVariant(m)
	params := telemetry.GenerateContentParams{
		ModelName:    m.Name(),
		InvocationID: ctx.InvocationID(),
		Request:      req,
		Backend:      backend,
		Provider:     genaiprovider.Resolve(m, backend),
		Stream:       useStream,
	}
	response := func(r *responseWithEventID) (*model.LLMResponse, string) { return r.LLMResponse, r.eventID }
	return telemetry.InstrumentGenerateContent(ctx, params, response, func(spanCtx context.Context) iter.Seq2[*responseWithEventID, error] {
		ctx := ctx.WithContext(spanCtx)
		return func(yield func(*responseWithEventID, error) bool) {
			// The partial chunks of a streamed response share one event id with
			// the response that completes them. An unrecovered error or an
			// emitted complete response ends the id; a dropped empty response
			// keeps it open. Whether the response was recovered, dropped, or
			// left partial is read after yield returns, because on-model-error
			// and after-model callbacks can replace it. A new id is drawn when
			// the next response arrives, never ahead of one.
			var eventID string
			for resp, err := range m.GenerateContent(ctx, req, useStream) {
				if resp == nil && err == nil {
					// Third-party model implementations may yield an empty response.
					continue
				}
				if eventID == "" {
					eventID = platform.NewUUID(ctx)
				}
				emitted := &responseWithEventID{LLMResponse: resp, eventID: eventID}
				if !yield(emitted, err) {
					return
				}
				// emitted.LLMResponse is non-nil whenever err is nil or
				// emitted.recovered is true; the empty case is skipped above.
				if (err != nil && !emitted.recovered) || (!emitted.dropped && !emitted.Partial) {
					eventID = ""
				}
			}
		}
	})
}

func (f *Flow) runAfterModelCallbacks(ctx agent.InvocationContext, llmResp *model.LLMResponse, stateDelta map[string]any, artifactDelta map[string]int64, llmErr error) (*model.LLMResponse, error) {
	pluginManager := pluginManagerFromContext(ctx)
	if pluginManager != nil {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := pluginManager.RunAfterModelCallback(cctx, llmResp, llmErr)
		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	for _, callback := range f.AfterModelCallbacks {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := callback(cctx, llmResp, llmErr)

		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	return nil, nil
}

func (f *Flow) runOnModelErrorCallbacks(ctx agent.InvocationContext, llmReq *model.LLMRequest, stateDelta map[string]any, artifactDelta map[string]int64, llmErr error) (*model.LLMResponse, error) {
	pluginManager := pluginManagerFromContext(ctx)
	if pluginManager != nil {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := pluginManager.RunOnModelErrorCallback(cctx, llmReq, llmErr)
		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	for _, callback := range f.OnModelErrorCallbacks {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := callback(cctx, llmReq, llmErr)

		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	return nil, nil
}

func (f *Flow) postprocess(ctx agent.InvocationContext, req *model.LLMRequest, resp *responseWithEventID) error {
	// apply response processor functions to the response in the configured order.
	for _, processor := range f.ResponseProcessors {
		if err := processor(ctx, req, resp.LLMResponse); err != nil {
			return err
		}
	}
	return nil
}

func (f *Flow) agentToRun(ctx agent.InvocationContext, agentName string) agent.Agent {
	// NOTE: in python, BaseLlmFlow._get_agent_to_run searches the entire agent
	// tree from the root_agent when processing _postprocess_handle_function_calls_async.
	// I think that is strange. In our version, we check the agents included in transferTarget.
	parents := parentmap.FromContext(ctx)
	agents := transferTargets(ctx.Agent(), parents[ctx.Agent().Name()])
	for _, agent := range agents {
		if agent.Name() == agentName {
			return agent
		}
	}
	return nil
}

func (f *Flow) finalizeModelResponseEvent(ctx agent.InvocationContext, resp *responseWithEventID, tools map[string]tool.Tool, stateDelta map[string]any, artifactDelta map[string]int64) *session.Event {
	// FunctionCall & FunctionResponse matching algorithm assumes non-empty function call IDs
	// but function call ID is optional in genai API and some models do not use the field.
	// Generate function call ids. (see functions.populate_client_function_call_id in python SDK)
	utils.PopulateClientFunctionCallID(ctx, resp.Content)

	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.ID = resp.eventID // TODO change NewEvent to accept event id
	ev.Author = ctx.Agent().Name()
	ev.Branch = ctx.Branch()
	ev.LLMResponse = *resp.LLMResponse
	ev.Actions.StateDelta = stateDelta
	ev.Actions.ArtifactDelta = artifactDelta

	// Populate ev.LongRunningToolIDs
	ev.LongRunningToolIDs = findLongRunningFunctionCallIDs(resp.Content, tools)

	return ev
}

// findLongRunningFunctionCallIDs iterates over the FunctionCalls and
// returns the callIDs of the long running functions
func findLongRunningFunctionCallIDs(c *genai.Content, tools map[string]tool.Tool) []string {
	set := make(map[string]struct{})
	// Iterate over function calls.
	for _, fc := range utils.FunctionCalls(c) {
		if tool, ok := tools[fc.Name]; ok && fc.ID != "" && tool.IsLongRunning() {
			// If the tool exists and is long-running, add its ID to the set.
			set[fc.ID] = struct{}{}
		}
	}
	// Transform the set (map keys) into a slice.
	return slices.Collect(maps.Keys(set))
}

type fakeTool struct {
	name string
}

func (f *fakeTool) Name() string      { return f.name }
func (*fakeTool) Description() string { return "Tool not found" }
func (*fakeTool) IsLongRunning() bool { return false }

var _ tool.Tool = (*fakeTool)(nil)

// newToolNotFoundError creates an error matching the specific Python format
func newToolNotFoundError(toolName string, availableTools []string) error {
	joinedTools := strings.Join(availableTools, ", ")

	return fmt.Errorf(`tool '%s' not found.
Available tools: %s

Possible causes:
  1. LLM hallucinated the function name - review agent instruction clarity
  2. Tool not registered - verify agent.tools list
  3. Name mismatch - check for typos

Suggested fixes:
  - Review agent instruction to ensure tool usage is clear
  - Verify tool is included in agent.tools list
  - Check for typos in function name`, toolName, joinedTools)
}

// toolNotFoundResponse is the function response the model gets for a call to
// toolName when no tool of that name is available and no callback answers
// it. The text is adk-python's, and it tells the model which tools it can
// call instead.
func toolNotFoundResponse(toolName string, availableTools []string) map[string]any {
	available := strings.Join(availableTools, ", ")
	if available == "" {
		available = "none"
	}
	return map[string]any{"error": fmt.Sprintf("Invoking `%s()` failed as no tool with that name is available. The tools you can call are: %s. You could retry, but it is IMPORTANT that you only call a tool from that list.", toolName, available)}
}

type cancelledToolContext struct {
	agent.Context
	// Marker: this is one of ADK's own context types, so the identity procedure
	// asks it rather than reading a session it does not have. Without it the
	// procedure would fall back to the embedded tool context's Session(), which
	// is nil by design, and a streaming tool that re-derives its context would
	// lose the acting user.
	adkcontext.Marker
	cancelCtx context.Context
}

func (c *cancelledToolContext) Done() <-chan struct{} {
	return c.cancelCtx.Done()
}

func (c *cancelledToolContext) Err() error {
	return c.cancelCtx.Err()
}

func (c *cancelledToolContext) Deadline() (deadline time.Time, ok bool) {
	return c.cancelCtx.Deadline()
}

func (c *cancelledToolContext) Value(key any) any {
	// Fails closed rather than dereferencing: this type carries the identity
	// marker, so the identity procedure asks it directly, and that ask can arrive
	// from inside http.RoundTripper where net/http does not recover.
	if c == nil || c.cancelCtx == nil {
		return nil
	}
	return c.cancelCtx.Value(key)
}

// displayableToolResultText renders a tool result as text for the case where
// SkipSummarization suppresses the LLM's own summary of it. It returns
// ok=false for results that carry nothing worth showing: error responses,
// and empty or null results such as those from control-flow-only tools
// (e.g. exitlooptool), which return no meaningful output of their own.
//
// Tools that wrap a single plain-text result under a "result" key (the
// convention used by agenttool) are shown as-is; anything else is rendered
// as JSON so structured results remain readable.
func displayableToolResultText(result map[string]any) (string, bool) {
	if len(result) == 0 {
		return "", false
	}
	if _, isErr := result["error"]; isErr {
		return "", false
	}
	if len(result) == 1 {
		if v, ok := result["result"]; ok {
			if v == nil {
				return "", false
			}
			if text, ok := v.(string); ok {
				return text, text != ""
			}
		}
	}
	b, err := marshalJSONNoHTMLEscape(result)
	if err != nil {
		return "", false
	}
	return string(b), true
}

// marshalJSONNoHTMLEscape is json.Marshal without HTML-escaping the output.
// json.Marshal escapes '<', '>' and '&' (e.g. a URL's "&" becomes "&"),
// which is meant for embedding JSON in HTML but only hurts readability of
// text meant for a chat transcript.
func marshalJSONNoHTMLEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

// handleFunctionCalls calls the functions for a unary turn and returns the
// merged function response event.
//
// TODO: accept filters to include/exclude function calls.
// TODO: check feasibility of running tool.Run concurrently.
func (f *Flow) handleFunctionCalls(ctx agent.InvocationContext, toolsDict map[string]tool.Tool, resp *model.LLMResponse, toolConfirmations map[string]*toolconfirmation.ToolConfirmation) (*session.Event, error) {
	return f.executeFunctionCalls(ctx, toolsDict, resp, toolConfirmations, nil)
}

func (f *Flow) handleLiveFunctionCalls(ctx agent.InvocationContext, toolsDict map[string]tool.Tool, resp *model.LLMResponse, liveSess *liveSessionImpl) (*session.Event, error) {
	return f.executeFunctionCalls(ctx, toolsDict, resp, nil, liveSess)
}

func (f *Flow) executeFunctionCalls(ctx agent.InvocationContext, toolsDict map[string]tool.Tool, resp *model.LLMResponse, toolConfirmations map[string]*toolconfirmation.ToolConfirmation, liveSess *liveSessionImpl) (mergedEvent *session.Event, err error) {
	fnCalls := utils.FunctionCalls(resp.Content)
	// adk-python lists tools in declaration order; toolsDict is a map, so the
	// names are sorted to keep the not-found error text deterministic.
	toolNames := slices.Sorted(maps.Keys(toolsDict))

	// Merged span for parallel tool calls - create only if there is more than one tool call.
	if len(fnCalls) > 1 {
		mergedCtx, mergedToolCallSpan := telemetry.StartTrace(ctx, "execute_tool (merged)")
		ctx = ctx.WithContext(mergedCtx)
		defer func() {
			telemetry.TraceMergedToolCallsResult(mergedToolCallSpan, mergedEvent, err)
			mergedToolCallSpan.End()
		}()
	}

	fnResponseEvents := make([]*session.Event, len(fnCalls))

	// Tool calls run via the context's task runner: concurrent goroutines by
	// default, or a caller-installed runner (platform.WithTaskRunner).
	tasks := make([]func(context.Context), len(fnCalls))
	for i, fnCall := range fnCalls {
		tasks[i] = func(taskCtx context.Context) {
			sctx, span := telemetry.StartExecuteToolSpan(taskCtx, telemetry.StartExecuteToolSpanParams{
				ToolName:  fnCall.Name,
				Args:      fnCall.Args,
				AgentName: ctx.Agent().Name(),
				Tool:      toolsDict[fnCall.Name],
			})
			completed := false
			defer func() {
				if !completed {
					telemetry.TraceToolResult(span, telemetry.TraceToolResultParams{
						Error: errToolCallPanicked,
					})
				}
				span.End()
			}()
			fnResponseEvents[i] = f.executeFunctionCall(ctx.WithContext(sctx), span, toolsDict, toolNames, fnCall, toolConfirmations, liveSess)
			completed = true
		}
	}
	platform.RunTasks(ctx, tasks)
	mergedEvent, err = mergeParallelFunctionResponseEvents(fnResponseEvents)
	if err != nil {
		return mergedEvent, err
	}
	return mergedEvent, nil
}

var errToolCallPanicked = errors.New("tool call panicked")

func (f *Flow) executeFunctionCall(
	toolCallCtx agent.InvocationContext,
	span *telemetry.ExecuteToolSpan,
	toolsDict map[string]tool.Tool,
	toolNames []string,
	fnCall *genai.FunctionCall,
	toolConfirmations map[string]*toolconfirmation.ToolConfirmation,
	liveSess *liveSessionImpl,
) *session.Event {
	var confirmation *toolconfirmation.ToolConfirmation
	if toolConfirmations != nil {
		confirmation = toolConfirmations[fnCall.ID]
	}
	toolCtx := agent.NewToolContext(toolCallCtx, fnCall.ID, &session.EventActions{StateDelta: make(map[string]any)}, confirmation)
	// The callbacks and the tool may edit the arguments; the function
	// call event keeps the ones the model sent. A call without args
	// reaches them as an empty map, so a tool that returns its args, as
	// set_model_response does, returns an object rather than nil.
	args := cloneArgs(fnCall.Args)

	var result map[string]any
	// toolRunErr preserves the original Go error behind result["error"] so
	// telemetry sees its real type and can distinguish cancellation.
	var toolRunErr error
	var curTool tool.Tool
	if fnCall.Name == "stop_streaming" {
		funcToStop, _ := fnCall.Args["function_name"].(string)
		var status string
		if liveSess != nil && liveSess.CancelAllStreamingTools(funcToStop) {
			status = fmt.Sprintf("Successfully stopped all running instances of %s", funcToStop)
		} else {
			status = fmt.Sprintf("No active streaming function named %s found", funcToStop)
		}
		result = map[string]any{"status": status}
	} else {
		var found bool
		curTool, found = toolsDict[fnCall.Name]
		if !found {
			// Before-tool callbacks may answer a call to a tool that does not
			// exist. Their answer then goes through the on-tool-error and
			// after-tool callbacks, as for a tool that exists.
			missing := &fakeTool{name: fnCall.Name}
			var err error
			result, err = f.runBeforeToolCallbacks(toolCtx, missing, args)
			if result != nil || err != nil {
				result, toolRunErr = f.finishToolCall(toolCtx, missing, args, result, err)
			} else {
				// Nothing answered and no tool runs, so the after-tool
				// callbacks are skipped.
				lookupErr := newToolNotFoundError(fnCall.Name, toolNames)
				result, err = f.runOnToolErrorCallbacks(toolCtx, missing, args, lookupErr)
				switch {
				case err == lookupErr: // No on-tool-error callback answered.
					result, toolRunErr = toolNotFoundResponse(fnCall.Name, toolNames), err
				case err != nil:
					errText, _ := toolinternal.ModelErrorText(fnCall.Name, err)
					result, toolRunErr = map[string]any{"error": errText}, err
				}
			}
		} else if streamTool, ok := curTool.(toolinternal.StreamingFunctionTool); ok {
			result, toolRunErr = f.callStreamingTool(toolCtx, streamTool, fnCall.ID, args, liveSess)
		} else if funcTool, ok := curTool.(toolinternal.FunctionTool); !ok {
			err := newToolNotFoundError(fnCall.Name, toolNames)
			result, err = f.runOnToolErrorCallbacks(toolCtx, &fakeTool{name: fnCall.Name}, args, err)
			if err != nil {
				errText, _ := toolinternal.ModelErrorText(fnCall.Name, err)
				result, toolRunErr = map[string]any{"error": errText}, err
			}
		} else {
			result, toolRunErr = f.callTool(toolCtx, funcTool, args)
		}
	}

	if result == nil {
		if d, ok := curTool.(toolinternal.ResponseDeferrer); ok && d.DefersResponse() {
			return nil
		}
		if curTool != nil && curTool.IsLongRunning() {
			return nil
		}
		result = map[string]any{"result": nil}
	}

	parts := []*genai.Part{
		{
			FunctionResponse: &genai.FunctionResponse{
				ID:       fnCall.ID,
				Name:     fnCall.Name,
				Response: result,
			},
		},
	}
	// SkipSummarization causes the parent agent loop to terminate on this
	// event (see session.Event.IsFinalResponse) without the LLM ever
	// seeing the function response. Since most UIs don't render function
	// response parts, attach the result as a visible text part so it
	// isn't silently dropped from the terminal event.
	//
	// This only applies to tools that opt in via
	// SkipSummarizationResultDisplayer (agenttool): SkipSummarization is
	// also set by tools whose result is an internal detail never meant
	// for display - e.g. a pending tool confirmation (see
	// RequestedToolConfirmations above) or a UI/widget tool's
	// acknowledgement - and those must not have their result leaked into
	// a visible text part.
	if actions := toolCtx.Actions(); actions.SkipSummarization {
		if displayer, ok := curTool.(toolinternal.SkipSummarizationResultDisplayer); ok && displayer.DisplayResultOnSkipSummarization() {
			if text, ok := displayableToolResultText(result); ok {
				parts = append(parts, &genai.Part{Text: text})
			}
		}
	}

	ev := session.NewEvent(toolCallCtx, toolCallCtx.InvocationID())
	ev.LLMResponse = model.LLMResponse{
		Content: &genai.Content{
			Role:  "user",
			Parts: parts,
		},
	}
	ev.Author = toolCallCtx.Agent().Name()
	ev.Branch = toolCallCtx.Branch()
	ev.Actions = *toolCtx.Actions()
	// A tool handler holds this EventActions for the whole call, and
	// everything on it lands on the persisted event. Compaction is the
	// framework's to write: see session.EventActions.Compaction.
	ev.Actions.Compaction = nil

	traceTool := curTool
	if traceTool == nil {
		traceTool = &fakeTool{name: fnCall.Name}
	}
	toolErr := toolRunErr
	resultErr := result["error"]
	if toolErr == nil && resultErr != nil {
		if err, ok := resultErr.(error); ok {
			toolErr = err
		} else if errStr, ok := resultErr.(string); ok {
			toolErr = errors.New(errStr)
		}
	}
	// A HITL confirmation pause is expected control flow, not a tool failure.
	if errors.Is(toolErr, tool.ErrConfirmationRequired) {
		toolErr = nil
	}
	// A recovered panic's own text holds the panic value and the stack.
	if p, ok := errors.AsType[*toolinternal.PanicError](toolErr); ok {
		toolErr = p.Redacted()
	}
	telemetry.TraceToolResult(span, telemetry.TraceToolResultParams{
		Description:   traceTool.Description(),
		ResponseEvent: ev,
		Error:         toolErr,
	})

	return ev
}

func (f *Flow) runOnToolErrorCallbacks(toolCtx agent.Context, tool tool.Tool, fArgs map[string]any, err error) (map[string]any, error) {
	return recoverToolPanic(toolCtx, tool.Name(), "OnToolError", func() (map[string]any, error) {
		pluginManager := pluginManagerFromContext(toolCtx)
		if pluginManager != nil {
			result, err := pluginManager.RunOnToolErrorCallback(toolCtx, tool, fArgs, err)
			if result != nil || err != nil {
				return result, err
			}
		}
		return f.invokeOnToolErrorCallbacks(toolCtx, tool, fArgs, err)
	})
}

// recoverToolPanic runs one step of a tool call and turns a panic in it into
// the error a panicking function tool returns, so that the step fails the call
// instead of ending the process. callback is the kind of callback the step
// runs, or empty when it runs the tool itself.
//
// adk-python ends the run when one of these steps raises, unless the step runs
// the tool and an on_tool_error callback answers, and cancels the calls of the
// turn that are still running. ADK Go fails only this call, because an error
// from a tool callback already becomes the call's function response.
//
// The error is also recorded on the tool's span when content capture on spans
// is enabled, because callbacks are optional.
//
// A tool that recovers its own panic returns it instead of raising it, so it
// never reaches the deferred recovery below: every tool built with functiontool
// does this. Running the tool therefore also records a *toolinternal.PanicError
// the step returned. Workflow's tool node reads the same error at the same
// point (ToolNode.runTool), though it files it on a node_panic span of its own
// rather than on the ambient one. Only the step that runs the tool records,
// because a callback step hands back the error the call already failed with,
// and recording that again would report one panic twice.
func recoverToolPanic(toolCtx agent.Context, toolName, callback string, step func() (map[string]any, error)) (result map[string]any, err error) {
	defer func() {
		if r := recover(); r != nil {
			stack := debug.Stack()
			var panicErr *toolinternal.PanicError
			if callback == "" {
				panicErr = toolinternal.NewPanicError(toolName, r, stack)
			} else {
				panicErr = toolinternal.NewCallbackPanicError(callback, toolName, r, stack)
			}
			telemetry.RecordPanic(trace.SpanFromContext(toolCtx), panicErr)
			result, err = nil, panicErr
		}
	}()
	result, err = step()
	if callback == "" {
		recordRecoveredToolPanic(toolCtx, err)
	}
	return result, err
}

// recordRecoveredToolPanic records on the tool's span a panic that the tool
// recovered itself and returned as a *toolinternal.PanicError, so that the
// panic value and the stack reach an operator. Without it they are lost: the
// function response the model reads is a generic message by design
// (toolinternal.ModelErrorText), the tool's span error is rebuilt from that
// message, and the tool callbacks that are handed the error itself are
// optional. err may be nil or any other error, which it ignores.
//
// err has to be a *PanicError itself rather than merely wrap one, so this does
// not use errors.AsType. An error that wraps one comes from a run further down,
// a sub-agent's tool reached through agenttool, which recorded that panic where
// it happened. Recording it again here would file a second report for one
// panic, on the span of a different tool, and with the value and the stack
// already redacted out of it.
func recordRecoveredToolPanic(toolCtx agent.Context, err error) {
	panicErr, ok := err.(*toolinternal.PanicError)
	if !ok {
		return
	}
	telemetry.RecordPanic(trace.SpanFromContext(toolCtx), panicErr)
}

// recoverStreamPanic returns the stream of streamTool with a panic in it turned
// into the error a panicking streaming function tool yields.
func recoverStreamPanic(streamTool toolinternal.StreamingFunctionTool, toolCtx agent.Context, args any) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		// Consumer panics must propagate, and a stopped consumer cannot receive errors.
		canYield := true
		callerYield := yield
		yield = func(chunk string, err error) bool {
			canYield = false
			canYield = callerYield(chunk, err)
			return canYield
		}
		defer func() {
			if r := recover(); r != nil {
				if !canYield {
					panic(r)
				}
				yield("", toolinternal.NewPanicError(streamTool.Name(), r, debug.Stack()))
			}
		}()
		streamTool.RunStream(toolCtx, args)(yield)
	}
}

func (f *Flow) runBeforeToolCallbacks(toolCtx agent.Context, tool tool.Tool, fArgs map[string]any) (map[string]any, error) {
	return recoverToolPanic(toolCtx, tool.Name(), "BeforeTool", func() (map[string]any, error) {
		if pluginManager := pluginManagerFromContext(toolCtx); pluginManager != nil {
			if result, err := pluginManager.RunBeforeToolCallback(toolCtx, tool, fArgs); result != nil || err != nil {
				return result, err
			}
		}
		return f.invokeBeforeToolCallbacks(toolCtx, tool, fArgs)
	})
}

// callTool runs the tool and its callbacks, returning the function response
// map and the underlying error if result["error"] was produced from one.
func (f *Flow) callTool(toolCtx agent.Context, tool toolinternal.FunctionTool, fArgs map[string]any) (map[string]any, error) {
	response, err := f.runBeforeToolCallbacks(toolCtx, tool, fArgs)
	if response == nil && err == nil {
		response, err = recoverToolPanic(toolCtx, tool.Name(), "", func() (map[string]any, error) {
			return tool.Run(toolCtx, fArgs)
		})
	}
	return f.finishToolCall(toolCtx, tool, fArgs, response, err)
}

func (f *Flow) callStreamingTool(toolCtx agent.Context, streamTool toolinternal.StreamingFunctionTool, callID string, args map[string]any, liveSess *liveSessionImpl) (map[string]any, error) {
	// A streaming tool goes through the same callback pipeline as a plain
	// function tool, in live mode and outside it, as it does in adk-python.
	// A callback that answers the call or fails it keeps the stream from starting.
	response, cbErr := f.runBeforeToolCallbacks(toolCtx, streamTool, args)
	if response != nil || cbErr != nil {
		// A callback answered the call, so the tool never runs.
		return f.finishToolCall(toolCtx, streamTool, args, response, cbErr)
	}

	if liveSess == nil {
		var sb strings.Builder
		var runErr error
		for chunk, err := range recoverStreamPanic(streamTool, toolCtx, args) {
			if err != nil {
				runErr = err
				break
			}
			sb.WriteString(chunk)
		}
		// The stream reports a panic as an error rather than raising it,
		// whether it was recovered in the tool or in recoverStreamPanic, so
		// neither reaches recoverToolPanic. The live branch below reads the
		// same stream and records its own, on a span of its own.
		recordRecoveredToolPanic(toolCtx, runErr)
		var streamed map[string]any
		if runErr == nil {
			streamed = map[string]any{"result": sb.String()}
		}
		return f.finishToolCall(toolCtx, streamTool, args, streamed, runErr)
	}

	cancelCtx, cancel := toolCtx.WithAgentCancel()
	cancelToolCtx := &cancelledToolContext{
		Context:   toolCtx,
		cancelCtx: cancelCtx,
	}
	// The stream outlives this call, so it gets its own copy of the arguments:
	// the before-tool callbacks' rewrites reach it, but a callback that keeps
	// args, or an after-tool callback that edits them, never shares a map with
	// the background goroutine.
	streamArgs := cloneArgs(args)
	// Registering before the after-tool callbacks run keeps a stop_streaming
	// call from the same batch able to find this call, as it was before the
	// callbacks ran here.
	liveSess.RegisterStreamingTool(streamTool.Name(), callID, cancel)
	// The after-tool callbacks see the pending-result placeholder the model
	// gets, and one that fails the call stops the stream before it starts.
	pending := map[string]any{"status": "The function is running asynchronously and the results are pending."}
	response, cbErr = f.finishToolCallResult(toolCtx, streamTool, args, pending, nil)
	if cbErr != nil {
		liveSess.UnregisterStreamingTool(streamTool.Name(), callID)
		cancel()
		errText, _ := toolinternal.ModelErrorText(streamTool.Name(), cbErr)
		return map[string]any{"error": errText}, cbErr
	}
	// A stop_streaming call in the same batch can run while the after-tool
	// callbacks do. It finds this tool registered, cancels it and reports
	// success, so the stream must not start once they return.
	if cancelCtx.Err() != nil {
		liveSess.UnregisterStreamingTool(streamTool.Name(), callID)
		return response, nil
	}
	go func() {
		defer func() {
			liveSess.UnregisterStreamingTool(streamTool.Name(), callID)
			cancel()
		}()
		for chunk, err := range recoverStreamPanic(streamTool, cancelToolCtx, streamArgs) {
			select {
			case <-cancelCtx.Done():
				return
			default:
			}
			if err != nil {
				// This goroutine outlives the call that started it, so the
				// tool's span has usually ended by the time the stream fails,
				// and a span that has ended records nothing. RecordPanicSpan
				// opens a span for the panic instead, which is what it is for.
				if panicErr, ok := err.(*toolinternal.PanicError); ok {
					telemetry.RecordPanicSpan(cancelToolCtx, panicErr.Redacted(), panicErr)
				}
				fmt.Printf("Error in streaming tool %s: %v\n", streamTool.Name(), err) //nolint:forbidigo // pre-slog call site
				return
			}
			updatedContent := &genai.Content{
				Role: "user",
				Parts: []*genai.Part{
					{
						Text: fmt.Sprintf("Function %s returned: %s", streamTool.Name(), chunk),
					},
				},
			}
			if err := liveSess.Send(agent.LiveRequest{Content: updatedContent}); err != nil {
				fmt.Printf("Failed to send content from streaming tool %s: %v\n", streamTool.Name(), err) //nolint:forbidigo // pre-slog call site
				return
			}
		}
	}()
	return response, nil
}

// finishToolCall passes the error of a tool call to the on-tool-error
// callbacks and its outcome to the after-tool callbacks, and returns the
// function response for the model along with any remaining error.
func (f *Flow) finishToolCall(toolCtx agent.Context, tool tool.Tool, fArgs, response map[string]any, err error) (map[string]any, error) {
	response, err = f.finishToolCallResult(toolCtx, tool, fArgs, response, err)
	if err != nil {
		errText, _ := toolinternal.ModelErrorText(tool.Name(), err)
		return map[string]any{"error": errText}, err
	}
	return response, nil
}

// finishToolCallResult is finishToolCall without the final step of turning an
// error into a function response, for a caller that acts on the error itself:
// a live streaming tool does not start when a callback has failed its call.
func (f *Flow) finishToolCallResult(toolCtx agent.Context, tool tool.Tool, fArgs, response map[string]any, err error) (map[string]any, error) {
	pluginManager := pluginManagerFromContext(toolCtx)
	var errorResponse map[string]any
	var cbErr error
	if err != nil {
		errorResponse, cbErr = f.runOnToolErrorCallbacks(toolCtx, tool, fArgs, err)
	}
	if errorResponse != nil || cbErr != nil {
		response = errorResponse
		err = cbErr
	}

	var alteredResponse map[string]any
	var alteredErr error
	if pluginManager != nil {
		alteredResponse, alteredErr = recoverToolPanic(toolCtx, tool.Name(), "AfterTool", func() (map[string]any, error) {
			return pluginManager.RunAfterToolCallback(toolCtx, tool, fArgs, response, err)
		})
	}
	if alteredResponse == nil && alteredErr == nil {
		alteredResponse, alteredErr = recoverToolPanic(toolCtx, tool.Name(), "AfterTool", func() (map[string]any, error) {
			return f.invokeAfterToolCallbacks(toolCtx, tool, fArgs, response, err)
		})
	}
	if alteredResponse != nil || alteredErr != nil {
		response = alteredResponse
		err = alteredErr
	}

	return response, err
}

// cloneArgs returns a copy of a function call's arguments for the callbacks
// and the tool to edit. Nested map[string]any and []any values, the shapes
// decoded JSON arguments hold, are copied too; other values are shared. A nil
// map becomes an empty one, so a callback can add an argument to a call that
// had none.
func cloneArgs(args map[string]any) map[string]any {
	out := make(map[string]any, len(args))
	for k, v := range args {
		out[k] = cloneArgValue(v)
	}
	return out
}

func cloneArgValue(v any) any {
	switch t := v.(type) {
	case map[string]any:
		if t == nil {
			return t
		}
		return cloneArgs(t)
	case []any:
		if t == nil {
			return t
		}
		out := make([]any, len(t))
		for i, e := range t {
			out[i] = cloneArgValue(e)
		}
		return out
	}
	return v
}

func (f *Flow) invokeBeforeToolCallbacks(toolCtx agent.Context, tool tool.Tool, fArgs map[string]any) (map[string]any, error) {
	for _, callback := range f.BeforeToolCallbacks {
		result, err := callback(toolCtx, tool, fArgs)
		if err != nil {
			return nil, err
		}
		// When a list of callbacks is provided, the callbacks will be called in the
		// order they are listed while a callback returns nil.
		if result != nil {
			return result, nil
		}
	}
	return nil, nil
}

func (f *Flow) invokeAfterToolCallbacks(toolCtx agent.Context, tool tool.Tool, fArgs, fResult map[string]any, fErr error) (map[string]any, error) {
	for _, callback := range f.AfterToolCallbacks {
		result, err := callback(toolCtx, tool, fArgs, fResult, fErr)
		if err != nil {
			return nil, err
		}
		// When a list of callbacks is provided, the callbacks will be called in the
		// order they are listed while a callback returns nil.
		if result != nil {
			return result, nil
		}
	}
	// If no callback returned a result/error, return the original result/error.
	return fResult, fErr
}

func (f *Flow) invokeOnToolErrorCallbacks(toolCtx agent.Context, tool tool.Tool, fArgs map[string]any, fErr error) (map[string]any, error) {
	for _, callback := range f.OnToolErrorCallbacks {
		result, err := callback(toolCtx, tool, fArgs, fErr)
		if err != nil {
			return nil, err
		}
		// When a list of callbacks is provided, the callbacks will be called in the
		// order they are listed while a callback returns nil.
		if result != nil {
			return result, nil
		}
	}
	// If no callback returned a result/error, return the original result/error.
	return nil, fErr
}

func mergeParallelFunctionResponseEvents(events []*session.Event) (*session.Event, error) {
	switch len(events) {
	case 0:
		return nil, nil
	case 1:
		return events[0], nil
	}
	var parts []*genai.Part
	var actions *session.EventActions
	var result *session.Event // first non-nil event, reused as the merged result
	for _, ev := range events {
		if ev == nil || ev.LLMResponse.Content == nil {
			continue
		}
		if result == nil {
			result = ev
		}
		parts = append(parts, ev.LLMResponse.Content.Parts...)
		actions = mergeEventActions(actions, &ev.Actions)
	}
	// All entries were nil (e.g. every call was long-running/deferred).
	if result == nil {
		return nil, nil
	}
	result.LLMResponse = model.LLMResponse{
		Content: &genai.Content{
			Role:  "user",
			Parts: parts,
		},
	}
	result.Actions = *actions
	return result, nil
}

func mergeEventActions(base, other *session.EventActions) *session.EventActions {
	// flows/llm_flows/functions.py merge_parallel_function_response_events
	if other == nil {
		return base
	}
	if base == nil {
		return other
	}
	if other.SkipSummarization {
		base.SkipSummarization = true
	}
	if other.TransferToAgent != "" {
		base.TransferToAgent = other.TransferToAgent
	}
	if other.Escalate {
		base.Escalate = true
	}
	if other.StateDelta != nil {
		base.StateDelta = deepMergeMap(base.StateDelta, other.StateDelta)
	}
	if other.ArtifactDelta != nil {
		base.ArtifactDelta = mergeArtifactDeltas(base.ArtifactDelta, other.ArtifactDelta)
	}
	if other.RequestedToolConfirmations != nil {
		if base.RequestedToolConfirmations == nil {
			base.RequestedToolConfirmations = make(map[string]toolconfirmation.ToolConfirmation)
		}
		maps.Copy(base.RequestedToolConfirmations, other.RequestedToolConfirmations)
	}
	if other.RequestedAuthConfigs != nil {
		if base.RequestedAuthConfigs == nil {
			base.RequestedAuthConfigs = make(map[string]toolauth.Config)
		}
		maps.Copy(base.RequestedAuthConfigs, other.RequestedAuthConfigs)
	}
	return base
}

// mergeArtifactDeltas merges artifact deltas, preferring higher versions.
// This is a deliberate divergance from adk-python which uses last-write-wins.
func mergeArtifactDeltas(dst, src map[string]int64) map[string]int64 {
	if dst == nil {
		return maps.Clone(src)
	}
	for key, value := range src {
		if dstVal, ok := dst[key]; ok {
			dst[key] = max(dstVal, value)
		} else {
			dst[key] = value
		}
	}
	return dst
}

func deepMergeMap(dst, src map[string]any) map[string]any {
	if dst == nil {
		dst = make(map[string]any)
	}
	for key, value := range src {
		if srcMap, ok := value.(map[string]any); ok {
			if dstMap, ok := dst[key].(map[string]any); ok {
				dst[key] = deepMergeMap(dstMap, srcMap)
				continue
			}
		}
		dst[key] = value
	}
	return dst
}

func pluginManagerFromContext(ctx context.Context) pluginManager {
	m, ok := ctx.Value(plugincontext.PluginManagerCtxKey).(pluginManager)
	if !ok {
		return nil
	}
	return m
}

type pluginManager interface {
	RunBeforeModelCallback(cctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error)
	RunAfterModelCallback(cctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error)
	RunOnModelErrorCallback(ctx agent.Context, llmRequest *model.LLMRequest, llmResponseError error) (*model.LLMResponse, error)
	RunBeforeToolCallback(ctx agent.Context, t tool.Tool, args map[string]any) (map[string]any, error)
	RunAfterToolCallback(ctx agent.Context, t tool.Tool, args, result map[string]any, err error) (map[string]any, error)
	RunOnToolErrorCallback(ctx agent.Context, t tool.Tool, args map[string]any, err error) (map[string]any, error)
}

// Asserted rather than left to the [adkcontext.Marker] embed: dropping the embed
// would also drop the import, breaking the build for an unrelated reason. This
// fails on the type.
var _ adkcontext.Source = (*cancelledToolContext)(nil)
