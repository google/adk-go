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

// Package agent provides entities to build agents using ADK.
package agent

import (
	"context"
	"errors"
	"fmt"
	"iter"

	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/adkcontext"
	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/plugininternal/plugincontext"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// Agent is the base interface which all agents must implement.
//
// Agents are created with ADK constructors to ensure correct
// init & configuration.
// The constructors are available in this package and its subpackages.
// For example: llmagent.New, workflow agents, remote agent or
// agent.New.
// NOTE: in future releases we will allow just implementing this interface.
// For now agent.New is a correct solution to create custom agents.
type Agent interface {
	Name() string
	Description() string
	Run(InvocationContext) iter.Seq2[*session.Event, error]
	SubAgents() []Agent
	FindAgent(name string) Agent
	FindSubAgent(name string) Agent

	internal() *agent
}

// LiveAgent is an optional interface implemented by [Agent] values that support
// bidirectional live runs.
//
// Preconditions on RunLive: ctx must be a non-nil InvocationContext carrying a
// session and, for LLM agents, a non-nil RunConfig (directly on ctx.RunConfig
// or installed by the runner).
//
// Postconditions: On success, RunLive returns a non-nil LiveSession, a
// single-use event sequence, and a nil error. Callers should start live runs
// through [RunLive] rather than calling the method directly so agent context
// derivation applies uniformly. Unlike [Agent.Run], live runs do not execute
// BeforeAgentCallbacks or AfterAgentCallbacks.
type LiveAgent interface {
	Agent
	RunLive(ctx InvocationContext) (LiveSession, iter.Seq2[*session.Event, error], error)
}

// RunLive starts a bidirectional live run of a using parent context ctx,
// preserving ctx.Branch(), ctx.Session(), ctx.InvocationID(),
// ctx.IsolationScope(), ctx.UserContent(), ctx.RunConfig(), and any attached
// [LiveRequestQueue].
//
// Preconditions: ctx and a must be non-nil, and a must implement [LiveAgent].
//
// Postconditions: Derives a child InvocationContext with Agent set to a (via
// ctx.WithICDelta) and invokes la.RunLive(childCtx), returning the resulting
// [LiveSession] and single-use event iterator. Unlike [Agent.Run], RunLive does
// not run BeforeAgentCallbacks, AfterAgentCallbacks, or plugin agent callbacks.
//
// Failure: Returns (nil, nil, err) synchronously if ctx is nil, a is nil, a
// does not implement [LiveAgent], or a's RunLive setup fails (such as missing
// RunConfig or unsupported live model). Subsequent runtime or connection errors
// are yielded by the returned event iterator.
//
// Safe for concurrent use provided ctx, its attached RunConfig/queue, and a
// satisfy their own concurrency contracts.
func RunLive(ctx InvocationContext, a Agent) (LiveSession, iter.Seq2[*session.Event, error], error) {
	if ctx == nil {
		return nil, nil, errors.New("invocation context must not be nil")
	}
	if a == nil {
		return nil, nil, errors.New("agent must not be nil")
	}
	la, ok := a.(LiveAgent)
	if !ok {
		return nil, nil, fmt.Errorf("agent %s does not support Live Run", a.Name())
	}
	childCtx := ctx.WithICDelta(&InvocationContextDelta{Agent: &a})
	return la.RunLive(childCtx)
}

// New creates an Agent with a custom logic defined by Run function. It returns
// an error if cfg.Name is empty or a sub-agent appears more than once in
// cfg.SubAgents.
func New(cfg Config) (Agent, error) {
	// Under agenttool or as a transfer target, an empty name puts an empty
	// function name or enum value in the parent's model request, which Vertex
	// AI rejects.
	if cfg.Name == "" {
		return nil, fmt.Errorf("error creating agent: name must not be empty")
	}
	subAgentSet := make(map[Agent]bool)
	for _, subAgent := range cfg.SubAgents {
		if _, ok := subAgentSet[subAgent]; ok {
			return nil, fmt.Errorf("error creating agent: subagent %q appears multiple times in subAgents", subAgent.Name())
		}
		subAgentSet[subAgent] = true
	}
	a := &agent{
		name:                 cfg.Name,
		description:          cfg.Description,
		subAgents:            cfg.SubAgents,
		beforeAgentCallbacks: cfg.BeforeAgentCallbacks,
		run:                  cfg.Run,
		afterAgentCallbacks:  cfg.AfterAgentCallbacks,
		State: agentinternal.State{
			AgentType: agentinternal.TypeCustomAgent,
		},
	}
	if cfg.RunLive != nil {
		return &liveCustomAgent{
			agent:   a,
			runLive: cfg.RunLive,
		}, nil
	}
	return a, nil
}

// Config is the configuration for creating a new Agent.
type Config struct {
	// Name must be a non-empty string, unique within the agent tree.
	// Agent name cannot be "user", since it's reserved for end-user's input.
	Name string
	// Description of the agent's capability.
	//
	// LLM uses this to determine whether to delegate control to the agent.
	// One-line description is enough and preferred.
	Description string
	// SubAgents are the child agents that this agent can delegate tasks to.
	// ADK will automatically set a parent of each sub-agent to this agent to
	// allow agent transferring across the tree.
	SubAgents []Agent

	// BeforeAgentCallbacks are called sequentially before the agent starts its
	// run. See [BeforeAgentCallback] for how return values affect execution.
	BeforeAgentCallbacks []BeforeAgentCallback
	// Run is the function that defines the agent's behavior. An agent without
	// one can be built, for example as a node in an agent tree, but running it
	// yields an error.
	Run func(InvocationContext) iter.Seq2[*session.Event, error]
	// AfterAgentCallbacks are called sequentially after the agent completes its
	// run. See [AfterAgentCallback] for when they are skipped and how return
	// values affect execution.
	AfterAgentCallbacks []AfterAgentCallback
	// RunLive defines custom bidirectional live behavior for an agent built with
	// [New]. When non-nil, the returned agent implements [LiveAgent]. When nil,
	// the returned agent does not implement [LiveAgent], matching agents that
	// support only unary Run.
	RunLive func(InvocationContext) (LiveSession, iter.Seq2[*session.Event, error], error)
}

// Artifacts interface provides methods to work with artifacts of the current
// session.
type Artifacts interface {
	Save(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error)
	List(context.Context) (*artifact.ListResponse, error)
	Load(ctx context.Context, name string) (*artifact.LoadResponse, error)
	// LoadVersion loads the specified version of name, or the latest version
	// when version is nil.
	LoadVersion(ctx context.Context, name string, version *int64) (*artifact.LoadResponse, error)
}

// Memory interface provides methods to access agent memory across the
// sessions of the current user_id.
type Memory interface {
	AddSessionToMemory(context.Context, session.Session) error
	SearchMemory(ctx context.Context, query string) (*memory.SearchResponse, error)
}

// BeforeAgentCallback runs before the agent.
// Non-nil content with no error is yielded as an event and skips the remaining
// before-agent callbacks, the agent run, and the after-agent callbacks.
//
// An error takes precedence over content, skips the remaining before-agent
// callbacks, and is yielded with a nil event. If the caller keeps iterating,
// the agent and after-agent callbacks can still run.
type BeforeAgentCallback func(Context) (*genai.Content, error)

// AfterAgentCallback runs after the agent completes. It is skipped if the
// invocation has ended or the caller stops iterating before that point.
// Non-nil content or an error skips the remaining after-agent callbacks.
// Content is yielded as an event; an error takes precedence and is yielded
// with a nil event.
type AfterAgentCallback func(Context) (*genai.Content, error)

type agent struct {
	agentinternal.State

	name, description string
	subAgents         []Agent

	beforeAgentCallbacks []BeforeAgentCallback
	run                  func(InvocationContext) iter.Seq2[*session.Event, error]
	afterAgentCallbacks  []AfterAgentCallback
}

func (a *agent) Name() string {
	return a.name
}

func (a *agent) Description() string {
	return a.description
}

func (a *agent) SubAgents() []Agent {
	return a.subAgents
}

func (a *agent) Run(ctx InvocationContext) iter.Seq2[*session.Event, error] {
	return a.runWithSelf(ctx, a)
}

func (a *agent) runWithSelf(ctx InvocationContext, self Agent) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		spanCtx, span := telemetry.StartNodeSpan(ctx, ctx, telemetry.OperationAgent{Agent: self})
		yield, endSpan := telemetry.WrapYield(span, yield, func(span trace.Span, event *session.Event, err error) {
			telemetry.TraceAgentResult(span, telemetry.TraceAgentResultParams{
				ResponseEvent: event,
				Error:         err,
			})
		})
		defer endSpan()

		aa := self
		var newCtx context.Context = ctx.WithContext(spanCtx)

		icDelta := &InvocationContextDelta{Agent: &aa, Context: &newCtx}

		nodeCtx := PromoteWithDelta(ctx, &CommonContextDelta{
			InvocationContextDelta: icDelta,
		})

		event, err := runBeforeAgentCallbacks(nodeCtx)
		if event != nil && a.OnBeforeAgentCallbackEvent != nil {
			a.OnBeforeAgentCallbackEvent(event)
		}
		if event != nil || err != nil {
			if err != nil {
				runOnAgentErrorCallbacks(nodeCtx, err)
			}
			if !yield(event, err) {
				return
			}
		}

		if nodeCtx.Ended() {
			return
		}

		// Matches adk-python, where an agent without a run implementation is
		// constructed fine and fails when run.
		if a.run == nil {
			err := fmt.Errorf("agent %q has no Run function", a.name)
			runOnAgentErrorCallbacks(nodeCtx, err)
			yield(nil, err)
			return
		}

		for event, err := range a.run(nodeCtx) {
			if err != nil {
				runOnAgentErrorCallbacks(nodeCtx, err)
			}
			if event != nil && event.Author == "" {
				event.Author = getAuthorForEvent(nodeCtx, event)
			}
			if !yield(event, err) {
				return
			}
		}

		if nodeCtx.Ended() {
			return
		}

		event, err = runAfterAgentCallbacks(nodeCtx)
		if err != nil {
			runOnAgentErrorCallbacks(nodeCtx, err)
		}
		if event != nil || err != nil {
			yield(event, err)
		}
	}
}

func (a *agent) internal() *agent {
	return a
}

func (a *agent) FindAgent(name string) Agent {
	if a.Name() == name {
		return a
	}
	return a.FindSubAgent(name)
}

func (a *agent) FindSubAgent(name string) Agent {
	for _, subAgent := range a.SubAgents() {
		if result := subAgent.FindAgent(name); result != nil {
			return result
		}
	}
	return nil
}

type liveCustomAgent struct {
	*agent
	runLive func(InvocationContext) (LiveSession, iter.Seq2[*session.Event, error], error)
}

func (a *liveCustomAgent) Run(ctx InvocationContext) iter.Seq2[*session.Event, error] {
	return a.runWithSelf(ctx, a)
}

func (a *liveCustomAgent) RunLive(ctx InvocationContext) (LiveSession, iter.Seq2[*session.Event, error], error) {
	if ctx == nil {
		return nil, nil, errors.New("invocation context must not be nil")
	}
	var ag Agent = a
	ctx = ctx.WithICDelta(&InvocationContextDelta{Agent: &ag})
	return a.runLive(ctx)
}

func (a *liveCustomAgent) FindAgent(name string) Agent {
	if a.Name() == name {
		return a
	}
	return a.FindSubAgent(name)
}

var _ LiveAgent = (*liveCustomAgent)(nil)

func getAuthorForEvent(ctx Context, event *session.Event) string {
	if event.LLMResponse.Content != nil && event.LLMResponse.Content.Role == genai.RoleUser {
		return genai.RoleUser
	}

	return ctx.Agent().Name()
}

// eventActionsFrom returns the actions a callback accumulated, less the fields
// that are the framework's to write rather than a callback's.
//
// A callback is handed the live [session.EventActions] so it can request state
// deltas, escalation and transfers, and the struct is then copied wholesale onto
// the persisted event. Anything on it that changes how later prompts are built
// has to be filtered out here, or the callback gets to set it.
func eventActionsFrom(actions *session.EventActions) session.EventActions {
	out := *actions
	out.Compaction = nil
	return out
}

// runBeforeAgentCallbacks checks if any beforeAgentCallback returns non-nil content
// then it skips agent run and returns callback result.
func runBeforeAgentCallbacks(ctx InvocationContext) (*session.Event, error) {
	agent := ctx.Agent()
	pluginManager := pluginManagerFromContext(ctx)

	actions := &session.EventActions{StateDelta: make(map[string]any), ArtifactDelta: make(map[string]int64)}
	callbackCtx := NewCallbackContextWithArtifactTracking(ctx, actions)

	if pluginManager != nil {
		content, err := pluginManager.RunBeforeAgentCallback(callbackCtx)
		if err != nil {
			return nil, fmt.Errorf("failed to run plugin before agent callback: %w", err)
		}
		if content != nil {
			event := session.NewEvent(ctx, ctx.InvocationID())
			event.LLMResponse = model.LLMResponse{
				Content: content,
			}
			event.Author = agent.Name()
			event.Branch = ctx.Branch()
			event.Actions = eventActionsFrom(actions)
			ctx.EndInvocation()
			return event, nil
		}
	}

	for _, callback := range ctx.Agent().internal().beforeAgentCallbacks {
		content, err := callback(callbackCtx)
		if err != nil {
			return nil, fmt.Errorf("failed to run before agent callback: %w", err)
		}
		if content == nil {
			continue
		}

		event := session.NewEvent(ctx, ctx.InvocationID())
		event.LLMResponse = model.LLMResponse{
			Content: content,
		}
		event.Author = agent.Name()
		event.Branch = ctx.Branch()
		event.Actions = eventActionsFrom(actions)
		ctx.EndInvocation()
		return event, nil
	}

	// check if has delta create event with it
	if len(actions.StateDelta) > 0 || len(actions.ArtifactDelta) > 0 {
		event := session.NewEvent(ctx, ctx.InvocationID())
		event.Author = agent.Name()
		event.Branch = ctx.Branch()
		event.Actions = eventActionsFrom(actions)
		return event, nil
	}

	return nil, nil
}

// runOnAgentErrorCallbacks notifies plugins that an error escaped the agent's
// run. Notification only: the caller still yields err, so a callback cannot
// recover from or replace the failure. An error is compared against the
// failing agent's own context: when that context is done, a cancellation or
// deadline error is not reported — including a deadline a parent agent or a
// workflow node imposed on it, since that deadline lives on the agent's own
// context.
//
// The context's cancellation cause, or any error wrapping it, is suppressed
// too, because errors.Is cannot tell an echo of the cancellation from an
// unrelated failure that wraps it; a caller that cancels with a cause should
// use an error value it owns. Errors that escape while the agent's context is
// still live are reported.
func runOnAgentErrorCallbacks(ctx InvocationContext, err error) {
	if ctx.Err() != nil && (errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Cause(ctx))) {
		return
	}
	pluginManager := pluginManagerFromContext(ctx)
	if pluginManager == nil {
		return
	}
	pluginManager.RunOnAgentErrorCallback(NewCallbackContext(ctx, nil), ctx.Agent(), err)
}

// runAfterAgentCallbacks checks if any afterAgentCallback returns non-nil content or a state modification
// then it create a new event with the new content and state delta.
func runAfterAgentCallbacks(ctx InvocationContext) (*session.Event, error) {
	agent := ctx.Agent()
	pluginManager := pluginManagerFromContext(ctx)

	actions := &session.EventActions{StateDelta: make(map[string]any), ArtifactDelta: make(map[string]int64)}
	callbackCtx := NewCallbackContextWithArtifactTracking(ctx, actions)

	if pluginManager != nil {
		content, err := pluginManager.RunAfterAgentCallback(callbackCtx)
		if err != nil {
			return nil, fmt.Errorf("failed to run plugin after agent callback: %w", err)
		}
		if content != nil {
			event := session.NewEvent(ctx, ctx.InvocationID())
			event.LLMResponse = model.LLMResponse{
				Content: content,
			}
			event.Author = agent.Name()
			event.Branch = ctx.Branch()
			event.Actions = eventActionsFrom(actions)
			return event, nil
		}
	}

	for _, callback := range agent.internal().afterAgentCallbacks {
		newContent, err := callback(callbackCtx)
		if err != nil {
			return nil, fmt.Errorf("failed to run after agent callback: %w", err)
		}
		if newContent == nil {
			continue
		}

		event := session.NewEvent(ctx, ctx.InvocationID())
		event.LLMResponse = model.LLMResponse{
			Content: newContent,
		}
		event.Author = agent.Name()
		event.Branch = ctx.Branch()
		event.Actions = eventActionsFrom(actions)
		// Deliberately not ending the invocation here, which matches the Python
		// ADK. Ended reports whether the invocation should stop early, and nothing
		// reads it after this point: running the after-agent callbacks is the last
		// step of the agent's Run loop. The flag is also local to this agent's
		// context and never propagates to a parent, so setting it here would imply
		// an effect it does not have.
		return event, nil
	}

	// check if has delta create event with it
	if len(actions.StateDelta) > 0 || len(actions.ArtifactDelta) > 0 {
		event := session.NewEvent(ctx, ctx.InvocationID())
		event.Author = agent.Name()
		event.Branch = ctx.Branch()
		event.Actions = eventActionsFrom(actions)
		return event, nil
	}
	return nil, nil
}

type invocationContext struct {
	context.Context
	adkcontext.Marker

	agent     Agent
	artifacts Artifacts
	memory    Memory
	session   session.Session

	invocationID   string
	branch         string
	isolationScope string
	userContent    *genai.Content
	runConfig      *RunConfig
	endInvocation  bool
}

// WithICDelta implements [InvocationContext].
func (c *invocationContext) WithICDelta(d *InvocationContextDelta) InvocationContext {
	if d == nil {
		return c
	}
	res := *c
	if d.UserContent != nil {
		res.userContent = *d.UserContent
	}
	if d.Branch != nil {
		res.branch = *d.Branch
	}
	if d.IsolationScope != nil {
		res.isolationScope = *d.IsolationScope
	}
	if d.Agent != nil {
		res.agent = *d.Agent
	}
	if d.Context != nil {
		res.Context = *d.Context
	}
	return &res
}

func (c *invocationContext) Agent() Agent {
	return c.agent
}

func (c *invocationContext) Artifacts() Artifacts {
	return c.artifacts
}

func (c *invocationContext) Memory() Memory {
	return c.memory
}

func (c *invocationContext) Session() session.Session {
	return c.session
}

// Value implements context.Context, answering the ADK identity key like every
// other invocation context so a promoted copy and this one cannot disagree. It
// owns its session, so no session means no identity — never the enclosing
// invocation's, whose user made no such call.
func (c *invocationContext) Value(key any) any {
	if c == nil {
		return nil
	}
	if key == adkcontext.IdentityKey {
		if id, ok := identityOf(func() session.Session { return c.session }); ok {
			return id
		}
		return nil
	}
	if c.Context == nil {
		return nil
	}
	return c.Context.Value(key)
}

func (c *invocationContext) InvocationID() string {
	return c.invocationID
}

func (c *invocationContext) Branch() string {
	return c.branch
}

func (c *invocationContext) IsolationScope() string {
	return c.isolationScope
}

func (c *invocationContext) UserContent() *genai.Content {
	return c.userContent
}

func (c *invocationContext) RunConfig() *RunConfig {
	return c.runConfig
}

func (c *invocationContext) EndInvocation() {
	c.endInvocation = true
}

func (c *invocationContext) Ended() bool {
	return c.endInvocation
}

func (c *invocationContext) WithContext(ctx context.Context) InvocationContext {
	newCtx := *c
	newCtx.Context = ctx
	return &newCtx
}

// ResumedInput always returns (nil, false) for the base
// invocation context. Implementations that carry a resume payload
// override this method.
func (c *invocationContext) ResumedInput(string) (any, bool) { return nil, false }

func pluginManagerFromContext(ctx context.Context) pluginManager {
	a := ctx.Value(plugincontext.PluginManagerCtxKey)
	m, ok := a.(pluginManager)
	if !ok {
		return nil
	}
	return m
}

type pluginManager interface {
	RunBeforeAgentCallback(cctx Context) (*genai.Content, error)
	RunAfterAgentCallback(cctx Context) (*genai.Content, error)
	RunOnAgentErrorCallback(cctx Context, a Agent, err error)
}

var _ InvocationContext = (*invocationContext)(nil)
