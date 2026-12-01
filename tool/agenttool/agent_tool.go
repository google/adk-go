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

// Package agenttool wraps an [agent.Agent] as a [tool.Tool] so another agent
// can invoke it in a per-call nested run.
package agenttool

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/adkcontext"
	"google.golang.org/adk/v2/internal/agent/compactionctx"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	"google.golang.org/adk/v2/internal/llminternal"
	imemory "google.golang.org/adk/v2/internal/memory"
	"google.golang.org/adk/v2/internal/plugininternal"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/internal/workflowinternal"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolutils"
)

var _ toolinternal.SkipSummarizationResultDisplayer = (*agentTool)(nil)

// agentTool implements a tool that allows an agent to call another agent.
type agentTool struct {
	agent             agent.Agent
	skipSummarization bool
	disablePlugins    bool
}

// Config holds the configuration for an agent tool.
type Config struct {
	// SkipSummarization, if true, ends the calling agent's turn with the
	// tool's response, without another call to its model, when the call
	// succeeds. A call that fails or panics clears SkipSummarization on the
	// calling tool context, whatever set it, so the calling model sees the
	// error. An OnToolErrorCallback or AfterToolCallback that recovers from a
	// failure can set SkipSummarization on the tool context again if its
	// replacement response should end the turn directly.
	SkipSummarization bool

	// DisablePlugins, if true, runs the wrapped agent without the plugins of
	// the calling runner. By default the nested run inherits them: their
	// agent, model, tool and OnEventCallback hooks also see the wrapped agent,
	// its model calls, its tools and its events, while the calling runner keeps
	// its run-level callbacks and closes its plugins. Inherited hooks,
	// including OnEventCallback, may be called concurrently when parallel
	// sub-agents or parallel tool calls invoke agent tools. With DisablePlugins
	// set, the calling runner's BeforeToolCallback and AfterToolCallback still
	// run around the agent tool call itself.
	DisablePlugins bool
}

// New wraps agent as a [tool.Tool] whose name and description match agent.
// If cfg is nil, SkipSummarization and DisablePlugins default to false.
// The returned tool is safe for concurrent use across goroutines and requests
// when agent and any shared [memory.Service] are safe for concurrent use.
//
// Declaration and Run resolve InputSchema from agent when it is an LLM agent,
// else recursively from SubAgents()[0]; when none is set, the tool declares a
// single required "request" string parameter. Run resolves OutputSchema from
// agent when it is an LLM agent, else recursively from the last sub-agent,
// skipping validation when that LLM agent saved its reply via OutputArtifact.
//
// Each Run call executes agent in a nested runner. What the nested run receives
// from the caller:
//   - Session identity and state: toolCtx.AppName() (else agent.Name() when
//     empty), toolCtx.UserID(), and caller state from toolCtx.State() (else
//     toolCtx.ReadonlyState() when State() is nil) overlaid with pending
//     toolCtx.Actions().StateDelta entries, excluding keys prefixed with "_adk"
//     or "temp:_adk". Persistent and scoped ("app:", "user:") keys seed the
//     per-call in-memory session. Forwarded "temp:" keys enter through the
//     nested run's opening state delta: top-level Go maps and slices are
//     shallow-copied while nested elements and non-container values keep their
//     identity. Non-partial nested events carrying non-empty Actions.StateDelta
//     write non-"temp:" entries back to toolCtx.State() in sorted key order.
//   - Run configuration: MaxLLMCalls (as an independent per-invocation budget
//     of the caller's size), HTTPOptions, Labels, and SaveInputBlobsAsArtifacts
//     from the calling run.
//   - Memory and artifacts: the calling runner's [memory.Service] scoped to the
//     child app name and toolCtx.UserID() (else a fresh per-call
//     [memory.InMemoryService] when the caller has none), and artifacts
//     forwarded through toolCtx.Artifacts().
//   - Plugins: unless Config.DisablePlugins is true, the calling runner's
//     agent, model, tool, and OnEventCallback hooks (suppressing partial SSE
//     chunks on OnEventCallback when the calling run is non-streaming).
//   - Token-threshold compaction: when the calling invocation has active
//     tail-retention compaction, a tail-retention-only copy (keeping an
//     explicit caller Summarizer, else lazily building a default LLMSummarizer
//     per executing LLM agent over its own model).
//   - Context cache configuration: when caching is active on the calling
//     invocation, a deep copy of [model.ContextCacheConfig] with TTL capped at
//     5 minutes (300 seconds, including the zero-value 30-minute default).
//
// What stays isolated to the caller:
//   - Streaming mode and model-call counter: the nested run always streams with
//     [agent.StreamingModeSSE] and counts model calls on its own budget.
//   - Session history, cache state, and internal or nested "temp:" state:
//     each Run creates a fresh in-memory session and cache ledger, excludes
//     "_adk" and "temp:_adk" state keys, and keeps nested "temp:" writes inside
//     the nested run.
//   - Post-invocation and sliding-window compaction, and run-level plugin
//     callbacks (OnUserMessageCallback, BeforeRunCallback, AfterRunCallback).
//
// Run returns a nil map and a non-nil error on invalid arguments, nested runner
// or state writeback failure, unclosed partial error or partial content
// streams, unresolved LongRunningToolIDs or RequestedInput pauses, OutputSchema
// validation failure, or a code-only failure with neither text nor
// ErrorMessage. Run returns a result map and a nil error when the sub-agent
// produces text (validated as a map or wrapped under "result" when OutputSchema
// is set, else joined with newlines under "result"), when it leaves no text
// after emitting an ErrorMessage (returning the latest ErrorMessage under
// "result"), or when it finishes cleanly with no text (returning {"result": ""}).
func New(agent agent.Agent, cfg *Config) tool.Tool {
	if cfg == nil {
		return &agentTool{
			agent:             agent,
			skipSummarization: false,
		}
	}
	return &agentTool{
		agent:             agent,
		skipSummarization: cfg.SkipSummarization,
		disablePlugins:    cfg.DisablePlugins,
	}
}

// Name implements tool.Tool.
func (t *agentTool) Name() string {
	return t.agent.Name()
}

// Description implements tool.Tool.
func (t *agentTool) Description() string {
	return t.agent.Description()
}

// IsLongRunning implements tool.Tool.
func (t *agentTool) IsLongRunning() bool {
	return false
}

// DisplayResultOnSkipSummarization implements
// toolinternal.SkipSummarizationResultDisplayer. When SkipSummarization is
// set, the sub-agent's result is the final answer, not an internal
// acknowledgement, so it should still be shown to the user.
func (t *agentTool) DisplayResultOnSkipSummarization() bool {
	return true
}

// Declaration returns the function declaration for the wrapped agent.
// It generates a function declaration based on the agent's input schema, else a
// default schema with a required "request" string parameter.
func (t *agentTool) Declaration() *genai.FunctionDeclaration {
	return workflowinternal.MakeFunctionDeclaration(t.agent)
}

// Run executes the wrapped agent with args in a fresh in-memory session and
// returns its result map.
//
// Only non-partial events produce a committed result; partial streaming chunks
// are ignored unless the stream ends without a closing non-partial event.
// Non-partial events carrying ErrorMessage or ErrorCode let the nested run
// finish: non-empty answer text wins, else the latest ErrorMessage is returned
// under "result" with a nil error, else a code-only failure returns an error.
func (t *agentTool) Run(toolCtx agent.Context, args any) (map[string]any, error) {
	succeeded := false
	// Set SkipSummarization only on a normal return and clear it on any error
	// or panic so the calling model sees every failure.
	defer func() {
		actions, _ := adkcontext.Recovered(toolCtx.Actions)
		if actions == nil {
			return
		}
		if !succeeded {
			actions.SkipSummarization = false
		} else if t.skipSummarization {
			actions.SkipSummarization = true
		}
	}()

	res, err := t.run(toolCtx, args)
	if err != nil {
		return res, err
	}
	succeeded = true
	return res, nil
}

func (t *agentTool) run(toolCtx agent.Context, args any) (map[string]any, error) {
	margs, ok := args.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("agentTool expects map[string]any arguments, got %T", args)
	}

	// Match Declaration's lookup so a composite agent takes its first
	// sub-agent's input schema.
	agentInputSchema := workflowinternal.InputSchema(t.agent)

	var content *genai.Content
	var err error
	if agentInputSchema != nil {
		if err = utils.ValidateMapOnSchema(margs, agentInputSchema, true); err != nil {
			return nil, fmt.Errorf("argument validation failed for agent %s: %w", t.agent.Name(), err)
		}
		jsonData, err := json.Marshal(margs)
		if err != nil {
			return nil, fmt.Errorf("error serializing tool arguments for agent %s: %w", t.agent.Name(), err)
		}
		content = genai.NewContentFromText(string(jsonData), genai.RoleUser)
	} else {
		input, ok := margs["request"]
		if !ok {
			return nil, fmt.Errorf("missing required argument 'request' for agent %s", t.agent.Name())
		}
		inputText, ok := input.(string)
		if !ok {
			inputText = fmt.Sprint(input)
		}
		content = genai.NewContentFromText(inputText, genai.RoleUser)
	}

	sessionService := session.InMemoryService()

	// Run under the caller's app name so sessions added to shared memory land
	// in the caller's scope.
	childApp := toolCtx.AppName()
	if childApp == "" {
		childApp = t.agent.Name()
	}

	r, err := runner.New(runner.Config{
		AppName:         childApp,
		Agent:           t.agent,
		SessionService:  sessionService,
		ArtifactService: artifactinternal.NewForwardingService(toolCtx.Artifacts()),
		MemoryService:   callerMemoryService(toolCtx),
		ContextCache:    childContextCacheConfig(toolCtx),
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create runner for agent %s: %w", t.agent.Name(), err)
	}

	stateMap, tempState := partitionSeedState(toolCtx)

	subSession, err := sessionService.Create(toolCtx, &session.CreateRequest{
		AppName: childApp,
		UserID:  toolCtx.UserID(),
		State:   stateMap,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create session for sub-agent %s: %w", t.agent.Name(), err)
	}

	var runOpts []runner.RunOption
	if len(tempState) > 0 {
		runOpts = append(runOpts, runner.WithStateDelta(tempState))
	}

	// TODO(dpasiukevich): verify agent loop termination.
	// Unless DisablePlugins is set, pass a single-hop mark so only this
	// sub-runner inherits the calling run's plugins.
	var runCtx context.Context = toolCtx
	if !t.disablePlugins {
		runCtx = plugininternal.WithInheritedPlugins(toolCtx)
	}
	runCtx = compactionctx.WithNestedCompaction(runCtx, compactionctx.FromContext(toolCtx).NestedConfig())
	eventCh := r.Run(runCtx, subSession.Session.UserID(), subSession.Session.ID(), content, nestedRunConfig(toolCtx), runOpts...)

	var (
		lastEvent              *session.Event
		lastPartialError       *session.Event
		unclosedPartialContent bool
		lastErrorMessage       string
		lastErrorCode          string
	)
	// Long-running calls and input requests that remain unanswered when the
	// nested run ends leave the sub-agent paused in a session about to be
	// discarded, so they cannot be resumed later.
	pendingIDs := map[string]bool{}
	for event, err := range eventCh {
		if err != nil {
			return nil, fmt.Errorf("error during execution of sub-agent %s: %w", t.agent.Name(), err)
		}
		// Partial chunks are uncommitted streaming fragments. Record partial
		// errors and content only as a fallback when the stream ends without a
		// closing non-partial event.
		if event.Partial {
			if event.ErrorCode != "" || event.ErrorMessage != "" {
				lastPartialError = event
			}
			if event.LLMResponse.Content != nil {
				unclosedPartialContent = true
			}
			continue
		}
		lastPartialError = nil
		unclosedPartialContent = false
		if err := t.forwardStateDelta(toolCtx, event.Actions.StateDelta); err != nil {
			return nil, err
		}
		if event.ErrorMessage != "" {
			lastErrorMessage = event.ErrorMessage
		} else if event.ErrorCode != "" {
			lastErrorCode = event.ErrorCode
		}
		for _, id := range event.LongRunningToolIDs {
			pendingIDs[id] = true
		}
		if event.RequestedInput != nil && event.RequestedInput.InterruptID != "" {
			pendingIDs[event.RequestedInput.InterruptID] = true
		}
		for _, fr := range utils.FunctionResponses(event.LLMResponse.Content) {
			delete(pendingIDs, fr.ID)
		}
		// Exclude error-bearing events so a streamed reply cut off by an error
		// never surfaces buffered partial text as a successful answer.
		if event.LLMResponse.Content != nil && event.ErrorCode == "" && event.ErrorMessage == "" {
			lastEvent = event
		}
	}

	if lastPartialError != nil {
		return nil, fmt.Errorf("error from sub-agent %q (code: %q, message: %q)", t.agent.Name(), lastPartialError.ErrorCode, lastPartialError.ErrorMessage)
	}

	if len(pendingIDs) > 0 {
		return nil, fmt.Errorf("sub-agent %q stopped waiting on unresolved long-running tool calls %v, which AgentTool cannot resume", t.agent.Name(), slices.Sorted(maps.Keys(pendingIDs)))
	}

	if lastEvent == nil {
		return t.noTextResult(lastErrorMessage, lastErrorCode, unclosedPartialContent)
	}

	var outputSchema *genai.Schema
	if llmAgent := workflowinternal.OutputLLMAgent(t.agent); llmAgent != nil {
		subState := llminternal.Reveal(llmAgent)
		// A sub-agent that saved its reply as OutputArtifact emits an artifact
		// reference as text rather than schema-formatted JSON.
		if !subState.SavedOutputArtifact(lastEvent) {
			outputSchema = subState.OutputSchema
		}
	}
	lastContent := lastEvent.LLMResponse.Content
	var textParts []string
	for _, part := range lastContent.Parts {
		if part == nil || part.Thought {
			continue
		}
		var text string
		switch {
		case part.Text != "":
			text = part.Text
		case outputSchema != nil:
			// Keep only answer text when validating structured output, the way
			// LlmAgent collects text when saving OutputKey.
			continue
		case part.CodeExecutionResult != nil && part.CodeExecutionResult.Output != "":
			text = strings.TrimRight(part.CodeExecutionResult.Output, "\n")
		case part.ExecutableCode != nil:
			text = part.ExecutableCode.Code
		}
		if text != "" {
			textParts = append(textParts, text)
		}
	}
	if len(textParts) == 0 {
		return t.noTextResult(lastErrorMessage, lastErrorCode, unclosedPartialContent)
	}
	if outputSchema != nil {
		joined := strings.Join(textParts, "")
		if strings.TrimSpace(joined) == "" {
			return t.noTextResult(lastErrorMessage, lastErrorCode, unclosedPartialContent)
		}
		return t.parseSchemaOutput(joined, outputSchema)
	}

	return map[string]any{"result": strings.Join(textParts, "\n")}, nil
}

const (
	adkStatePrefix     = "_adk"
	tempADKStatePrefix = session.KeyPrefixTemp + adkStatePrefix
	// maxChildAgentCacheTTL caps the cache TTL propagated to an agent tool's
	// nested runner so caches created inside a per-call session expire promptly
	// after the tool returns.
	maxChildAgentCacheTTL = 300 * time.Second
)

func nestedRunConfig(toolCtx agent.Context) agent.RunConfig {
	nestedCfg := agent.RunConfig{
		StreamingMode: agent.StreamingModeSSE,
	}
	if rc := runconfig.FromContext(toolCtx); rc != nil {
		nestedCfg.SaveInputBlobsAsArtifacts = rc.SaveInputBlobsAsArtifacts
		nestedCfg.MaxLLMCalls = rc.MaxLLMCalls
		nestedCfg.HTTPOptions = rc.HTTPOptions
		nestedCfg.Labels = rc.Labels
	}
	return nestedCfg
}

// childContextCacheConfig returns a deep copy of the calling invocation's
// context cache configuration with TTL capped at maxChildAgentCacheTTL, or nil
// when caching is disabled on ctx. A zero TTL (the 30-minute default) is
// capped to maxChildAgentCacheTTL; a positive TTL at most maxChildAgentCacheTTL
// is kept unchanged.
func childContextCacheConfig(ctx context.Context) *model.ContextCacheConfig {
	parent := llminternal.ContextCacheConfigFromContext(ctx)
	if parent == nil {
		return nil
	}
	cfg := llminternal.CloneContextCacheConfig(parent)
	if cfg.TTL == 0 || cfg.TTL > maxChildAgentCacheTTL {
		cfg.TTL = maxChildAgentCacheTTL
	}
	return cfg
}

// partitionSeedState splits caller state (including uncommitted entries in
// toolCtx.Actions().StateDelta) into persistent session seed entries and
// one-way temp: entries, excluding "_adk*" and "temp:_adk*" keys and
// shallow-copying top-level maps and slices in temp: entries.
func partitionSeedState(toolCtx agent.Context) (persistent, temp map[string]any) {
	persistent = make(map[string]any)
	record := func(k string, v any) {
		if strings.HasPrefix(k, adkStatePrefix) || strings.HasPrefix(k, tempADKStatePrefix) {
			return
		}
		if strings.HasPrefix(k, session.KeyPrefixTemp) {
			if temp == nil {
				temp = make(map[string]any)
			}
			temp[k] = shallowCopyTempValue(v)
			return
		}
		persistent[k] = v
	}

	var seedState session.ReadonlyState
	if st, ok := adkcontext.Recovered(toolCtx.State); ok && st != nil {
		seedState = st
	} else if ro, ok := adkcontext.Recovered(toolCtx.ReadonlyState); ok && ro != nil {
		seedState = ro
	}
	if seedState != nil {
		for k, v := range seedState.All() {
			record(k, v)
		}
	}
	if actions, ok := adkcontext.Recovered(toolCtx.Actions); ok && actions != nil {
		for k, v := range actions.StateDelta {
			record(k, v)
		}
	}
	return persistent, temp
}

// shallowCopyTempValue returns a top-level shallow copy of v when v is a
// non-nil map or slice, keeping its concrete type and leaving nested elements
// aliased. All other values (including nil containers and handles) are returned
// as they are.
func shallowCopyTempValue(v any) any {
	if v == nil {
		return nil
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Map:
		if rv.IsNil() {
			return v
		}
		out := reflect.MakeMapWithSize(rv.Type(), rv.Len())
		for it := rv.MapRange(); it.Next(); {
			out.SetMapIndex(it.Key(), it.Value())
		}
		return out.Interface()
	case reflect.Slice:
		if rv.IsNil() {
			return v
		}
		out := reflect.MakeSlice(rv.Type(), rv.Len(), rv.Len())
		reflect.Copy(out, rv)
		return out.Interface()
	default:
		return v
	}
}

// callerMemoryService returns the calling runner's memory service from toolCtx,
// else a fresh per-call in-memory service when none is available.
// adkcontext.Recovered guards Memory() reads for test doubles embedding
// agent.StrictContextMock without overriding Memory.
func callerMemoryService(toolCtx agent.Context) memory.Service {
	if mem, ok := adkcontext.Recovered(toolCtx.Memory); ok {
		if svc := imemory.ServiceFrom(mem); svc != nil {
			return svc
		}
	}
	return memory.InMemoryService()
}

// forwardStateDelta writes non-temp: state changes of a non-partial nested
// event to the calling context's state in sorted key order.
func (t *agentTool) forwardStateDelta(toolCtx agent.Context, delta map[string]any) error {
	var keys []string
	for k := range delta {
		if !strings.HasPrefix(k, session.KeyPrefixTemp) {
			keys = append(keys, k)
		}
	}
	if len(keys) == 0 {
		return nil
	}
	st := toolCtx.State()
	if st == nil {
		return fmt.Errorf("failed to forward state delta from sub-agent %s: parent tool context state is nil", t.agent.Name())
	}
	slices.Sort(keys)
	for _, k := range keys {
		if err := st.Set(k, delta[k]); err != nil {
			return fmt.Errorf("failed to forward state key %q from sub-agent %s: %w", k, t.agent.Name(), err)
		}
	}
	return nil
}

// noTextResult returns the result of a nested run that left no text: an error
// when the stream ended on unclosed partial content chunks or reported only an
// ErrorCode, else the latest ErrorMessage under "result" ("" when none).
func (t *agentTool) noTextResult(lastErrorMessage, lastErrorCode string, unclosedPartialContent bool) (map[string]any, error) {
	if unclosedPartialContent {
		return nil, fmt.Errorf("sub-agent %q ended on unclosed partial streaming chunks without a final event", t.agent.Name())
	}
	if lastErrorMessage == "" && lastErrorCode != "" {
		return nil, fmt.Errorf("error from sub-agent %q (code: %q, message: %q)", t.agent.Name(), lastErrorCode, "")
	}
	return map[string]any{"result": lastErrorMessage}, nil
}

// parseSchemaOutput parses and validates the reply of a sub-agent that has an
// output schema. A JSON object becomes the result map directly; any other
// allowed value is wrapped under "result".
func (t *agentTool) parseSchemaOutput(outputText string, schema *genai.Schema) (map[string]any, error) {
	v, err := utils.ValidateOutputSchemaValue(outputText, schema)
	if err != nil {
		return nil, fmt.Errorf("output validation failed for sub-agent %s: %w", t.agent.Name(), err)
	}
	if m, ok := v.(map[string]any); ok {
		return m, nil
	}
	return map[string]any{"result": v}, nil
}

// ProcessRequest adds the agent tool's function declaration to the LLM request.
func (t *agentTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, t)
}
