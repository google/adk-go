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

// Package adka2a allows exposing ADK agents via A2A.
//
// NewExecutor returns an a2a-go AgentExecutor. To serve it over HTTP, wrap it
// with a2a-go's request handler and transport-specific HTTP handler, such as
// [a2asrv.NewHandler] and [a2asrv.NewJSONRPCHandler].
//
// Deprecated: Use google.golang.org/adk/v2/server/adka2a/v2 instead.
//
// [a2asrv.NewHandler]: https://pkg.go.dev/github.com/a2aproject/a2a-go/a2asrv#NewHandler
// [a2asrv.NewJSONRPCHandler]: https://pkg.go.dev/github.com/a2aproject/a2a-go/a2asrv#NewJSONRPCHandler
package adka2a

import (
	"context"
	"errors"
	"fmt"
	"maps"

	"github.com/a2aproject/a2a-go/a2a"
	"github.com/a2aproject/a2a-go/a2asrv"
	"github.com/a2aproject/a2a-go/a2asrv/eventqueue"
	"github.com/a2aproject/a2a-go/log"
	a2av2 "github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	a2asrvv2 "github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	v2 "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
)

// BeforeExecuteCallback is the callback which will be called before an execution is started.
type BeforeExecuteCallback func(ctx context.Context, reqCtx *a2asrv.RequestContext) (context.Context, error)

// AfterEventCallback is the callback which will be called after an ADK event is converted to an A2A event.
type AfterEventCallback func(ctx ExecutorContext, event *session.Event, processed *a2a.TaskArtifactUpdateEvent) error

// AfterExecuteCallback is the callback which will be called after an execution resolved into a completed or failed task.
type AfterExecuteCallback func(ctx ExecutorContext, finalEvent *a2a.TaskStatusUpdateEvent, err error) error

// A2APartConverter is a custom converter for converting A2A parts to GenAI parts.
// For the parts it does not convert itself, an implementation should call
// [v2.ToGenAIPartWithPolicy] with a2av0.ToV1Part(part) and the configured
// FileURIPolicy (nil is the default policy): [ToGenAIPart] denies every file
// URI unless the ADK_ALLOW_ALL_FILE_URIS environment variable is "1" or "true".
// The converter runs before BeforeExecuteCallback, in the request's context,
// so a predicate it reaches through ToGenAIPartWithPolicy does not see values
// the callback adds. The executor's own check of the converter's parts, when
// FileURIPolicy is set, runs after the callback.
// nil returns are considered intentionally dropped parts.
type A2APartConverter func(ctx context.Context, a2aEvent a2a.Event, part a2a.Part) (*genai.Part, error)

// GenAIPartConverter is a custom converter for converting GenAI parts to A2A parts.
// Implementations should generally remember to leverage adka2a.ToA2APart for default conversions
// nil returns are considered intentionally dropped parts.
type GenAIPartConverter func(ctx context.Context, adkEvent *session.Event, part *genai.Part) (a2a.Part, error)

// A2AExecutionCleanupCallback is a callback which will be called after an execution or cancellation has completed or failed.
type A2AExecutionCleanupCallback func(ctx context.Context, reqCtx *a2asrv.RequestContext, subAgentCards []*a2a.AgentCard, result a2a.SendMessageResult, cause error)

// OutputMode controls how artifacts are produced.
type OutputMode = v2.OutputMode

// Runner is an interface matching [runner.Runner] API.
// It exists to let users use custom runner implementations with A2A agent executor.
type Runner = v2.Runner

// RunnerProvider is a [Runner] factory function. The provided plugin must be installed in the returned [Runner] for
// callbacks taking [ExecutorContext] to work correctly.
type RunnerProvider func(ctx context.Context, reqCtx *a2asrv.RequestContext, plugin *plugin.Plugin) (RunnerConfig, Runner, error)

const (
	// OutputArtifactPerRun produces a single artifact per [runner.Runner.Run].
	OutputArtifactPerRun OutputMode = v2.OutputArtifactPerRun
	// OutputArtifactPerEvent produces an artifact per non-partial [session.Event].
	// While agent is emitting events an artifact is build incrementally (parts are append to it).
	// The next partial event replaces accumulated contents and seals the artifact, meaning
	// the next event from this agent will create a new artifact.
	OutputArtifactPerEvent OutputMode = v2.OutputArtifactPerEvent
)

// RunnerConfig is part of the runner configuration executor code depends on.
// Custom [RunnerProvider] needs to return it back to callers.
type RunnerConfig = v2.RunnerConfig

// ExecutorConfig allows to configure Executor.
type ExecutorConfig struct {
	// RunnerConfig is used for creating a default RunnerProvider. The field is ignored when RunnerProvider is set.
	RunnerConfig runner.Config
	// RunnerProvider is a function which allows to control how a runner is created.
	// If not provided the default provider is used which calls [runner.New] with the RunnerConfig field.
	RunnerProvider RunnerProvider

	// RunConfig is the configuration which will be passed to [runner.Runner.Run] during A2A Execute invocation.
	RunConfig agent.RunConfig

	// BeforeExecuteCallback is the callback which will be called before an execution is started.
	// It can be used to instrument a context or prevent the execution by returning an error.
	// It runs after the caller's message is converted and RunnerProvider is called, and before the
	// message's file URIs are checked: FileURIPolicy sees the context the callback returns, and a
	// message it rejects is never checked. Changes the callback makes to reqCtx.Message do not reach
	// the agent, which gets the message as the caller sent it.
	BeforeExecuteCallback BeforeExecuteCallback

	// AfterEventCallback is the callback which will be called after an ADK event is successfully converted to an A2A event.
	// This gives an opportunity to enrich the event with additional metadata or abort the execution by returning an error.
	// The callback is not invoked for errors originating from ADK or event processing. Such errors are converted to
	// TaskStatusUpdateEvent-s with TaskStateFailed state. If needed these can be intercepted using AfterExecuteCallback.
	AfterEventCallback AfterEventCallback

	// AfterExecuteCallback is the callback which will be called after an execution resolved into a completed or failed task.
	// This gives an opportunity to enrich the event with additional metadata or log it.
	AfterExecuteCallback AfterExecuteCallback

	// A2APartConverter is a custom converter for converting A2A parts to GenAI parts.
	// For the parts it does not convert itself, an implementation should call
	// [v2.ToGenAIPartWithPolicy] with a2av0.ToV1Part(part) and the configured
	// FileURIPolicy (nil is the default policy): [ToGenAIPart] denies every
	// file URI unless the ADK_ALLOW_ALL_FILE_URIS environment variable is
	// "1" or "true".
	// The converter runs before BeforeExecuteCallback, in the request's context,
	// so a predicate it reaches through ToGenAIPartWithPolicy does not see
	// values the callback adds. The executor's own check of the converter's
	// parts, when FileURIPolicy is set, runs after the callback.
	// nil returns are considered intentionally dropped parts.
	A2APartConverter A2APartConverter

	// FileURIPolicy decides which file URIs in the caller's message reach the
	// model, as [v2.ExecutorConfig.FileURIPolicy] does. Nil is the default
	// policy, which denies them all unless the ADK_ALLOW_ALL_FILE_URIS
	// environment variable is "1" or "true": see [fileuri.Policy]. When A2APartConverter
	// is set, a nil policy leaves file URIs to the converter, and a policy set
	// here also checks every part the converter returns. Like the v2 policy, it
	// checks a message when it arrives: sessions stored before the upgrade keep
	// the file references they already hold.
	FileURIPolicy *fileuri.Policy

	// GenAIPartConverter is a custom converter for converting GenAI parts to A2A parts.
	// Implementations should generally remember to leverage [adka2a.ToA2APart] for default conversions
	// nil returns are considered intentionally dropped parts.
	GenAIPartConverter GenAIPartConverter

	// OutputMode controls how artifacts are produced. Can be [OutputArtifactPerRun] or [OutputArtifactPerEvent].
	// Defaults to [OutputArtifactPerRun].
	OutputMode OutputMode

	// A2AExecutionCleanupCallback is a callback which will be called after an execution or cancellation has completed or failed.
	// If not provided, the default behavior is to log the failure cause, if any.
	A2AExecutionCleanupCallback A2AExecutionCleanupCallback
}

var (
	_ a2asrv.AgentExecutor         = (*Executor)(nil)
	_ a2asrv.AgentExecutionCleaner = (*Executor)(nil)
)

// Executor is the legacy AgentExecutor implementation which delegates to [v2.Executor].
type Executor struct {
	impl *v2.Executor
}

// NewExecutor creates an initialized [Executor] instance.
func NewExecutor(config ExecutorConfig) *Executor {
	v1Config := v2.ExecutorConfig{
		RunnerConfig:  config.RunnerConfig,
		RunConfig:     config.RunConfig,
		OutputMode:    config.OutputMode,
		FileURIPolicy: config.FileURIPolicy,
	}

	if config.RunnerProvider != nil {
		v1Config.RunnerProvider = func(ctx context.Context, execCtx *a2asrvv2.ExecutorContext, plugin *plugin.Plugin) (RunnerConfig, Runner, error) {
			return config.RunnerProvider(ctx, toRequestContext(execCtx), plugin)
		}
	}

	if config.BeforeExecuteCallback != nil {
		v1Config.BeforeExecuteCallback = func(ctx context.Context, execCtx *a2asrvv2.ExecutorContext) (context.Context, error) {
			legacyReqCtx := toRequestContext(execCtx)
			newCtx, err := config.BeforeExecuteCallback(ctx, legacyReqCtx)
			if err != nil {
				return nil, err
			}
			v1ExecCtx, err := toExecutorContext(newCtx, legacyReqCtx)
			if err != nil {
				return nil, err
			}
			*execCtx = *v1ExecCtx
			return newCtx, nil
		}
	}

	if config.AfterEventCallback != nil {
		v1Config.AfterEventCallback = func(ctx v2.ExecutorContext, adkEvent *session.Event, a2aEvent *a2av2.TaskArtifactUpdateEvent) error {
			legacyEvent := a2av0.FromV1TaskArtifactUpdateEvent(a2aEvent)
			if err := config.AfterEventCallback(executorContextWrapper{ctx}, adkEvent, legacyEvent); err != nil {
				return err
			}
			newV1Event, err := a2av0.ToV1Event(legacyEvent)
			if err != nil {
				return err
			}
			if converted, ok := newV1Event.(*a2av2.TaskArtifactUpdateEvent); ok {
				*a2aEvent = *converted
			}
			return nil
		}
	}

	if config.AfterExecuteCallback != nil {
		v1Config.AfterExecuteCallback = func(ctx v2.ExecutorContext, finalEvent *a2av2.TaskStatusUpdateEvent, err error) error {
			legacyEvent := a2av0.FromV1TaskStatusUpdateEvent(finalEvent)
			if cbErr := config.AfterExecuteCallback(executorContextWrapper{ctx}, legacyEvent, err); cbErr != nil {
				return cbErr
			}
			newV1Event, convErr := a2av0.ToV1Event(legacyEvent)
			if convErr != nil {
				return convErr
			}
			if converted, ok := newV1Event.(*a2av2.TaskStatusUpdateEvent); ok {
				*finalEvent = *converted
			}
			return nil
		}
	}

	if config.A2APartConverter != nil {
		v1Config.A2APartConverter = func(ctx context.Context, a2aEvent a2av2.Event, part *a2av2.Part) (*genai.Part, error) {
			legacyEvent, err := a2av0.FromV1Event(a2aEvent)
			if err != nil {
				return nil, fmt.Errorf("a2a event conversion failed: %w", err)
			}
			return config.A2APartConverter(ctx, legacyEvent, a2av0.FromV1Part(part))
		}
	}

	if config.GenAIPartConverter != nil {
		v1Config.GenAIPartConverter = func(ctx context.Context, adkEvent *session.Event, part *genai.Part) (*a2av2.Part, error) {
			legacyPart, err := config.GenAIPartConverter(ctx, adkEvent, part)
			if err != nil {
				return nil, err
			}
			return a2av0.ToV1Part(legacyPart), nil
		}
	}

	if config.A2AExecutionCleanupCallback != nil {
		v1Config.A2AExecutionCleanupCallback = func(ctx context.Context, execCtx *a2asrvv2.ExecutorContext, subAgentCards []*a2av2.AgentCard, result a2av2.SendMessageResult, cause error) {
			legacyReqCtx := toRequestContext(execCtx)
			legacySubAgentCards := make([]*a2a.AgentCard, len(subAgentCards))
			for i, card := range subAgentCards {
				legacySubAgentCards[i] = a2av0.FromV1AgentCard(card)
			}
			var legacyResult a2a.SendMessageResult
			if !isNilV2Result(result) {
				legacyEvent, err := a2av0.FromV1Event(result)
				if err != nil {
					log.Warn(ctx, "failed to convert SendMessageResult to legacy format", "error", err)
					config.A2AExecutionCleanupCallback(ctx, legacyReqCtx, legacySubAgentCards, nil, errors.Join(cause, fmt.Errorf("SendMessageResult conversion failed: %w", err)))
					return
				}
				var ok bool
				legacyResult, ok = legacyEvent.(a2a.SendMessageResult)
				if !ok {
					log.Warn(ctx, "conversion result is not a2a.SendMessageResult", "type", fmt.Sprintf("%T", legacyEvent))
					config.A2AExecutionCleanupCallback(ctx, legacyReqCtx, legacySubAgentCards, nil, errors.Join(cause, fmt.Errorf("conversion result is not a2a.SendMessageResult: %T", legacyEvent)))
					return
				}
			}
			config.A2AExecutionCleanupCallback(ctx, legacyReqCtx, legacySubAgentCards, legacyResult, cause)
		}
	}

	return &Executor{impl: v2.NewExecutor(v1Config)}
}

// Execute runs the agent for the given request, writing resulting events to the queue.
func (e *Executor) Execute(ctx context.Context, reqCtx *a2asrv.RequestContext, queue eventqueue.Queue) error {
	execCtx, err := toExecutorContext(ctx, reqCtx)
	if err != nil {
		return err
	}

	ctx, callCtx := a2asrvv2.NewCallContext(ctx, execCtx.ServiceParams)
	if execCtx.User.Authenticated {
		callCtx.User = a2asrvv2.NewAuthenticatedUser(execCtx.User.Name, execCtx.User.Attributes)
	}

	for event, err := range e.impl.Execute(ctx, execCtx) {
		if err != nil {
			return err
		}
		legacyEvent, lErr := a2av0.FromV1Event(event)
		if lErr != nil {
			return lErr
		}
		if err := queue.Write(ctx, legacyEvent); err != nil {
			return err
		}
	}

	return nil
}

// Cancel cancels the in-progress execution for the given request, writing any
// resulting events to the queue.
func (e *Executor) Cancel(ctx context.Context, reqCtx *a2asrv.RequestContext, queue eventqueue.Queue) error {
	v2ReqCtx, err := toExecutorContext(ctx, reqCtx)
	if err != nil {
		return err
	}

	for event, err := range e.impl.Cancel(ctx, v2ReqCtx) {
		if err != nil {
			return err
		}
		legacyEvent, lErr := a2av0.FromV1Event(event)
		if lErr != nil {
			return lErr
		}
		if err := queue.Write(ctx, legacyEvent); err != nil {
			return err
		}
	}

	return nil
}

// Cleanup releases resources associated with a completed request.
func (e *Executor) Cleanup(ctx context.Context, reqCtx *a2asrv.RequestContext, result a2a.SendMessageResult, cause error) {
	execCtx, err := toExecutorContext(ctx, reqCtx)
	if err != nil {
		log.Warn(ctx, "failed to convert request context to executor context", "error", err)
		return
	}

	var v2Result a2av2.SendMessageResult
	if !isNilLegacyResult(result) {
		v2Event, err := a2av0.ToV1Event(result)
		if err != nil {
			log.Warn(ctx, "failed to convert result to v2 event", "error", err)
			return
		}

		var ok bool
		v2Result, ok = v2Event.(a2av2.SendMessageResult)
		if !ok {
			log.Warn(ctx, "converted event is not SendMessageResult", "type", fmt.Sprintf("%T", v2Event))
			return
		}
	}

	e.impl.Cleanup(ctx, execCtx, v2Result, cause)
}

func isNilLegacyResult(result a2a.SendMessageResult) bool {
	if result == nil {
		return true
	}
	switch v := result.(type) {
	case *a2a.Task:
		return v == nil
	case *a2a.Message:
		return v == nil
	default:
		return false
	}
}

func isNilV2Result(result a2av2.SendMessageResult) bool {
	if result == nil {
		return true
	}
	switch v := result.(type) {
	case *a2av2.Task:
		return v == nil
	case *a2av2.Message:
		return v == nil
	default:
		return false
	}
}

// ExecutorContext provides read-only information about the context of an A2A agent execution.
// An execution starts with a user message and ends with a task in a terminal or input-required state.
type ExecutorContext interface {
	context.Context

	// SessionID is ID of the session. It is passed as contextID in A2A request.
	SessionID() string
	// UserID is ID of the user who made the request. The information is either extracted from [a2asrv.CallContext]
	// or derived from session ID for unauthenticated requests.
	UserID() string
	// AgentName is the name of the root agent.
	AgentName() string
	// ReadonlyState provides a view of the current session state.
	ReadonlyState() session.ReadonlyState
	// Events provides a readonly view of the current session events.
	Events() session.Events
	// UserContent is a converted A2A message which is passed to runner.Run.
	UserContent() *genai.Content
	// RequestContext contains information about the original A2A Request, the current task and related tasks.
	RequestContext() *a2asrv.RequestContext
}

type executorContextWrapper struct {
	v2.ExecutorContext
}

func (w executorContextWrapper) RequestContext() *a2asrv.RequestContext {
	v1Ctx := w.ExecutorContext.RequestContext()
	return toRequestContext(v1Ctx)
}

func toRequestContext(ctx *a2asrvv2.ExecutorContext) *a2asrv.RequestContext {
	var relatedTasks []*a2a.Task
	for _, t := range ctx.RelatedTasks {
		relatedTasks = append(relatedTasks, a2av0.FromV1Task(t))
	}

	return &a2asrv.RequestContext{
		ContextID:    ctx.ContextID,
		Message:      a2av0.FromV1Message(ctx.Message),
		StoredTask:   a2av0.FromV1Task(ctx.StoredTask),
		TaskID:       a2a.TaskID(ctx.TaskID),
		Metadata:     ctx.Metadata,
		RelatedTasks: relatedTasks,
	}
}

func toExecutorContext(ctx context.Context, reqCtx *a2asrv.RequestContext) (*a2asrvv2.ExecutorContext, error) {
	user := &a2asrvv2.User{Authenticated: false}
	reqMeta := make(map[string][]string)
	if callCtx, ok := a2asrv.CallContextFrom(ctx); ok {
		user = &a2asrvv2.User{Name: callCtx.User.Name(), Authenticated: callCtx.User.Authenticated()}
		maps.Insert(reqMeta, callCtx.RequestMeta().List())
	}

	storedTask, err := a2av0.ToV1Task(reqCtx.StoredTask)
	if err != nil {
		return nil, err
	}

	var relatedTasks []*a2av2.Task
	for _, t := range reqCtx.RelatedTasks {
		v1Task, err := a2av0.ToV1Task(t)
		if err != nil {
			return nil, err
		}
		relatedTasks = append(relatedTasks, v1Task)
	}

	v1Msg, err := a2av0.ToV1Message(reqCtx.Message)
	if err != nil {
		return nil, err
	}

	return &a2asrvv2.ExecutorContext{
		ContextID:     reqCtx.ContextID,
		Message:       v1Msg,
		TaskID:        a2av2.TaskID(reqCtx.TaskID),
		StoredTask:    storedTask,
		RelatedTasks:  relatedTasks,
		Metadata:      reqCtx.Metadata,
		User:          user,
		ServiceParams: a2asrvv2.NewServiceParams(reqMeta),
	}, nil
}
