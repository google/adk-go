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
	"slices"

	"github.com/a2aproject/a2a-go/a2a"
	"github.com/a2aproject/a2a-go/a2asrv"
	"github.com/a2aproject/a2a-go/a2asrv/eventqueue"
	"github.com/a2aproject/a2a-go/log"
	a2av2 "github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	a2asrvv2 "github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/internal/cancelqueue"
	v2 "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

// BeforeExecuteCallback is the callback which will be called before an execution is started.
type BeforeExecuteCallback func(ctx context.Context, reqCtx *a2asrv.RequestContext) (context.Context, error)

// AfterEventCallback is the callback which will be called after an ADK event is converted to an A2A event.
type AfterEventCallback func(ctx ExecutorContext, event *session.Event, processed *a2a.TaskArtifactUpdateEvent) error

// AfterExecuteCallback is the callback which will be called after an execution resolved into a completed or failed task.
type AfterExecuteCallback func(ctx ExecutorContext, finalEvent *a2a.TaskStatusUpdateEvent, err error) error

// A2APartConverter is a custom converter for converting A2A parts to GenAI parts.
// It returns the GenAI parts that replace the A2A part it is given, in order:
// a nil or empty result drops the part, and a nil element or an error fails
// the conversion. To keep the default conversion for a part, return
// [ToGenAIParts] of a slice holding it, which drops a part that carries
// nothing.
type A2APartConverter func(ctx context.Context, a2aEvent a2a.Event, part a2a.Part) ([]*genai.Part, error)

// GenAIPartConverter is a custom converter for converting GenAI parts to A2A parts.
// It returns the A2A parts that replace the GenAI part it is given, in order:
// a nil or empty result drops the part, and a nil element or an error fails
// the conversion. To keep the default conversion for a part, return
// [ToA2AParts] of a slice holding it, which drops a part that carries nothing.
// The library sets metadata on the parts it receives, so a converter must not
// return parts it reuses.
type GenAIPartConverter func(ctx context.Context, adkEvent *session.Event, part *genai.Part) ([]a2a.Part, error)

// A2AExecutionCleanupCallback is a callback which will be called after an execution or cancellation has completed or failed.
type A2AExecutionCleanupCallback func(ctx context.Context, reqCtx *a2asrv.RequestContext, subAgentCards []*a2a.AgentCard, result a2a.SendMessageResult, cause error)

// OutputMode controls how artifacts are produced.
type OutputMode = v2.OutputMode

// Runner is an interface matching [runner.Runner] API.
// It exists to let users use custom runner implementations with A2A agent executor.
type Runner = v2.Runner

// AbortableRunner is [v2.AbortableRunner], an optional interface that a
// [Runner] may implement to receive a task-cancellation abort signal from
// [Executor].
type AbortableRunner = v2.AbortableRunner

// ErrTaskAlreadyRunning is [v2.ErrTaskAlreadyRunning].
var ErrTaskAlreadyRunning = v2.ErrTaskAlreadyRunning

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

// RunRequest is [v2.RunRequest]: the arguments of one [Runner] Run call, as a [RequestConverter] produces them.
//
// EXPERIMENTAL: RunRequest is experimental; its API and behavior may change or be removed in a later version.
type RunRequest = v2.RunRequest

// RequestConverter is the v0.3 form of [v2.RequestConverter], with the same contract: it converts an A2A request
// into the arguments of the agent run, replacing the default conversion that [DefaultRequestConverter] exposes.
//
// reqCtx is the v0.3 form of the request as the executor received it, after [BeforeExecuteCallback]; its Message is
// never nil. partConverter is [ExecutorConfig.A2APartConverter] and may be nil. The converter must not modify reqCtx
// and must be safe for concurrent use. An error, or a RunRequest with an empty UserID or a nil Content, fails the
// task with a final failed status update whose only text part is the error text; an error that reports cancellation
// is returned from Execute and nothing is written to the queue.
//
// EXPERIMENTAL: RequestConverter is experimental; its API and behavior may change or be removed in a later version.
type RequestConverter func(ctx context.Context, reqCtx *a2asrv.RequestContext, partConverter A2APartConverter) (RunRequest, error)

// ADKEventConverter is the v0.3 form of [v2.ADKEventConverter], with the same contract: it converts one ADK event
// into the A2A events written to the queue for it, in order, replacing the default conversion to one artifact
// update. It returns v0.3 events, which the executor converts to the v2 form before it checks them, so each must
// be a non-nil [*a2a.TaskStatusUpdateEvent] or [*a2a.TaskArtifactUpdateEvent]: a nil element fails the task with
// the text "event converter returned a nil event", any other kind with "event converter returned an unsupported
// event".
//
// EXPERIMENTAL: ADKEventConverter is experimental; its API and behavior may change or be removed in a later version.
type ADKEventConverter func(ctx context.Context, event *session.Event) ([]a2a.Event, error)

// StreamMode is [v2.StreamMode].
//
// EXPERIMENTAL: StreamMode is experimental; its API and behavior may change or be removed in a later version.
type StreamMode = v2.StreamMode

// The stream modes of [v2.StreamMode].
const (
	// StreamByExtension is [v2.StreamByExtension].
	//
	// EXPERIMENTAL: StreamByExtension is experimental; its API and behavior may change or be removed in a later version.
	StreamByExtension = v2.StreamByExtension

	// StreamLegacy is [v2.StreamLegacy].
	//
	// EXPERIMENTAL: StreamLegacy is experimental; its API and behavior may change or be removed in a later version.
	StreamLegacy = v2.StreamLegacy

	// StreamNew is [v2.StreamNew].
	//
	// EXPERIMENTAL: StreamNew is experimental; its API and behavior may change or be removed in a later version.
	StreamNew = v2.StreamNew
)

// LegacyEventConverter is the v0.3 form of [v2.LegacyEventConverter], with the same contract. It returns v0.3
// events, which the executor converts to the v2 form before it checks them; ctx is the execution's
// [InterceptorContext] and partConverter is [ExecutorConfig.GenAIPartConverter].
//
// EXPERIMENTAL: LegacyEventConverter is experimental; its API and behavior may change or be removed in a later version.
type LegacyEventConverter func(ctx InterceptorContext, event *session.Event, partConverter GenAIPartConverter) ([]a2a.Event, error)

// ADKEventConverterProvider is the v0.3 form of [v2.ADKEventConverterProvider], with the same contract: the
// executor calls it once per Execute, with the task of the run and [ExecutorConfig.GenAIPartConverter] (nil when
// unset), and uses the [ADKEventConverter] it returns for that run only. It must be safe for concurrent use.
//
// EXPERIMENTAL: ADKEventConverterProvider is experimental; its API and behavior may change or be removed in a later version.
type ADKEventConverterProvider func(ctx context.Context, task a2a.TaskInfo, partConverter GenAIPartConverter) (ADKEventConverter, error)

// DefaultRequestConverter is the v0.3 form of [v2.DefaultRequestConverter]. It returns the converter the
// executor uses when [ExecutorConfig.RequestConverter] is nil: the message becomes content with role "user"
// whatever its A2A role, the session id is the context id, the user id is the name of the authenticated caller
// of the call context in ctx, else "A2A_USER_" followed by the context id, and the run config is base.
// reqCtx must not be nil and its Message must not be nil. A message that cannot be converted returns
// `a2a message conversion failed: %w` wrapping the part converter's error; a request context that cannot be
// converted to the v2 form returns that conversion error. The zero base is valid. The returned function is safe
// for concurrent use.
//
// A custom [RequestConverter] that changes only some of the run's arguments can call it and edit its result.
//
// EXPERIMENTAL: DefaultRequestConverter is experimental; its API and behavior may change or be removed in a later version.
func DefaultRequestConverter(base agent.RunConfig) RequestConverter {
	convert := v2.DefaultRequestConverter(base)
	return func(ctx context.Context, reqCtx *a2asrv.RequestContext, partConverter A2APartConverter) (RunRequest, error) {
		execCtx, err := toExecutorContext(ctx, reqCtx)
		if err != nil {
			return RunRequest{}, err
		}
		v2Ctx, _ := withV2CallContext(ctx, execCtx)
		return convert(v2Ctx, execCtx, toV2PartConverter(partConverter))
	}
}

// ExecuteInterceptor is the v0.3 form of [v2.ExecuteInterceptor], with the same contract: it bundles the optional
// hooks one interceptor runs before the runner is resolved, once per converted A2A event, and once on the final
// status update of a run that ended normally. The zero value does nothing.
//
// The hooks receive and return v0.3 values, which the executor converts to and from the v2 form. A v2 status
// update has no Final field, so the executor ignores the Final of a status update that AfterEvent or AfterAgent
// returns, and writes the update with Final set when its state is terminal, input-required or auth-required.
type ExecuteInterceptor struct {
	// BeforeAgent is the v0.3 form of [v2.ExecuteInterceptor.BeforeAgent]. reqCtx is the v0.3 form of the request
	// the previous hook returned, or the caller's for the first hook; the hook must not modify it and returns the
	// request the execution continues with. An error, or a nil request context with a nil error, makes Execute
	// return an error and write nothing to the queue.
	BeforeAgent func(ctx context.Context, reqCtx *a2asrv.RequestContext) (*a2asrv.RequestContext, error)

	// AfterEvent is the v0.3 form of [v2.ExecuteInterceptor.AfterEvent]: it receives the v0.3 form of each
	// converted A2A event and returns the events written to the queue in its place. A nil element in the result
	// fails the task with the text "after event interceptor returned a nil event".
	AfterEvent func(ctx InterceptorContext, event a2a.Event, adkEvent *session.Event) ([]a2a.Event, error)

	// AfterAgent is the v0.3 form of [v2.ExecuteInterceptor.AfterAgent]: it receives the v0.3 form of the final
	// status update and returns the update written to the queue in its place.
	AfterAgent func(ctx InterceptorContext, finalEvent *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error)
}

// InterceptorContext is the v0.3 form of [v2.InterceptorContext]: the [ExecutorContext] of one execution, with the
// app name and artifact service, passed to the AfterEvent and AfterAgent hooks of an [ExecuteInterceptor].
// RequestContext returns the v0.3 form of the request the BeforeAgent hooks returned. Only the executor implements it.
type InterceptorContext interface {
	ExecutorContext

	// AppName returns the AppName of the [RunnerConfig] the runner provider returned for this execution.
	AppName() string

	// ArtifactService returns the artifact service of the [RunnerConfig] the runner provider returned for this
	// execution, or nil when none was configured.
	ArtifactService() artifact.Service

	v2Context() v2.InterceptorContext
}

// NewIncludeArtifactsInA2AEventInterceptor is the v0.3 form of [v2.NewIncludeArtifactsInA2AEventInterceptor],
// returning an [ExecuteInterceptor] whose AfterEvent hook attaches saved ADK artifacts referenced by
// adkEvent.Actions.ArtifactDelta as v0.3 [*a2a.TaskArtifactUpdateEvent] values after the converted event.
//
// It delegates to [v2.NewIncludeArtifactsInA2AEventInterceptor], preserving event unchanged as the first element
// of the returned slice and converting any appended v2 artifact updates with [a2av0.FromV1TaskArtifactUpdateEvent].
// Safe for concurrent use across concurrent executions on a shared [Executor].
func NewIncludeArtifactsInA2AEventInterceptor() ExecuteInterceptor {
	v2Interceptor := v2.NewIncludeArtifactsInA2AEventInterceptor()
	return ExecuteInterceptor{
		AfterEvent: func(ctx InterceptorContext, event a2a.Event, adkEvent *session.Event) ([]a2a.Event, error) {
			if ctx == nil {
				return nil, errors.New("interceptor context is nil")
			}
			v2Ctx := ctx.v2Context()
			if v2Ctx == nil {
				return nil, errors.New("interceptor context is nil")
			}
			var v2Event a2av2.Event
			switch v := event.(type) {
			case *a2a.TaskStatusUpdateEvent:
				if v == nil {
					return []a2a.Event{event}, nil
				}
				v2Event = &a2av2.TaskStatusUpdateEvent{
					TaskID:    a2av2.TaskID(v.TaskID),
					ContextID: v.ContextID,
					Metadata:  v.Metadata,
				}
			case *a2a.TaskArtifactUpdateEvent:
				if v == nil {
					return []a2a.Event{event}, nil
				}
				v2Event = &a2av2.TaskArtifactUpdateEvent{
					TaskID:    a2av2.TaskID(v.TaskID),
					ContextID: v.ContextID,
					Metadata:  v.Metadata,
				}
			default:
				return []a2a.Event{event}, nil
			}

			v2Events, err := v2Interceptor.AfterEvent(v2Ctx, v2Event, adkEvent)
			if err != nil {
				return nil, err
			}
			if len(v2Events) <= 1 {
				return []a2a.Event{event}, nil
			}
			out := make([]a2a.Event, 1, len(v2Events))
			out[0] = event
			for _, ev := range v2Events[1:] {
				au, ok := ev.(*a2av2.TaskArtifactUpdateEvent)
				if !ok {
					return nil, fmt.Errorf("unexpected v2 artifact update event type %T", ev)
				}
				out = append(out, a2av0.FromV1TaskArtifactUpdateEvent(au))
			}
			return out, nil
		},
	}
}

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
	BeforeExecuteCallback BeforeExecuteCallback

	// AfterEventCallback is the callback which will be called after an ADK event is successfully converted to an A2A event.
	// This gives an opportunity to enrich the event with additional metadata or abort the execution by returning an error.
	// The callback is not invoked for errors originating from ADK or event processing. Such errors are converted to
	// TaskStatusUpdateEvent-s with TaskStateFailed state. If needed these can be intercepted using AfterExecuteCallback.
	// It receives artifact updates only; on the legacy stream the default conversion makes none.
	AfterEventCallback AfterEventCallback

	// AfterExecuteCallback is the callback which will be called after an execution resolved into a completed or failed task.
	// This gives an opportunity to enrich the event with additional metadata or log it.
	AfterExecuteCallback AfterExecuteCallback

	// A2APartConverter is a custom converter for converting A2A parts to GenAI parts; see
	// [A2APartConverter] for what its result means. A nil value uses [ToGenAIPart].
	A2APartConverter A2APartConverter

	// GenAIPartConverter is a custom converter for converting GenAI parts to A2A parts; see
	// [GenAIPartConverter] for what its result means. A nil value uses [ToA2APart].
	GenAIPartConverter GenAIPartConverter

	// OutputMode controls how artifacts are produced. Can be [OutputArtifactPerRun] or [OutputArtifactPerEvent].
	// Defaults to [OutputArtifactPerRun]. It applies to the new stream only.
	OutputMode OutputMode

	// A2AExecutionCleanupCallback is a callback which will be called after an execution or cancellation has completed or failed.
	// If not provided, the default behavior is to log the failure cause, if any.
	A2AExecutionCleanupCallback A2AExecutionCleanupCallback

	// ExposeErrorDetails is the v0.3 form of [v2.ExecutorConfig.ExposeErrorDetails]: when false (the default),
	// uncaught server errors send "agent run failed" in failed task status updates instead of raw error strings.
	ExposeErrorDetails bool

	// RequestConverter replaces the default conversion of the A2A request into a run request.
	// Nil means [DefaultRequestConverter] over RunConfig. When set, RunConfig is not read by the executor.
	//
	// EXPERIMENTAL: ExecutorConfig.RequestConverter is experimental; its API and behavior may change or be removed in a later version.
	RequestConverter RequestConverter

	// ADKEventConverterProvider replaces the default conversion of ADK events to artifact updates.
	// Nil means the default: one artifact update per event with parts, shaped by OutputMode. When set,
	// OutputMode is not read for the run. It applies to the new stream only.
	//
	// EXPERIMENTAL: ExecutorConfig.ADKEventConverterProvider is experimental; its API and behavior may change or be removed in a later version.
	ADKEventConverterProvider ADKEventConverterProvider

	// ExecuteInterceptors is the v0.3 form of [v2.ExecutorConfig.ExecuteInterceptors], with the same contract: the
	// interceptors whose hooks run in every execution, in the order of [ExecuteInterceptor]. Nil or empty means
	// none. [NewExecutor] copies the list.
	//
	// EXPERIMENTAL: ExecutorConfig.ExecuteInterceptors is experimental; its API and behavior may change or be removed in a later version.
	ExecuteInterceptors []ExecuteInterceptor

	// Stream is the v0.3 form of [v2.ExecutorConfig.Stream]: it selects the stream Execute writes. The zero value
	// selects the new stream when the request's X-A2A-Extensions header lists [v2.ADKExtensionURI], and the legacy
	// stream otherwise. Set it to [StreamNew] to keep the stream this executor wrote for every request before the
	// legacy stream existed. Any value other than the three constants makes Execute return an "unknown stream mode"
	// error, naming the value, and write no event.
	//
	// EXPERIMENTAL: ExecutorConfig.Stream is experimental; its API and behavior may change or be removed in a later version.
	Stream StreamMode

	// LegacyEventConverter is the v0.3 form of [v2.ExecutorConfig.LegacyEventConverter]: it replaces
	// [v2.LegacyEventToA2AEvents] on the legacy stream. Nil means v2.LegacyEventToA2AEvents. The new stream does not
	// read it; ADKEventConverterProvider and OutputMode apply to the new stream only.
	//
	// EXPERIMENTAL: ExecutorConfig.LegacyEventConverter is experimental; its API and behavior may change or be removed in a later version.
	LegacyEventConverter LegacyEventConverter
}

var (
	_ a2asrv.AgentExecutor         = (*Executor)(nil)
	_ a2asrv.AgentExecutionCleaner = (*Executor)(nil)
)

// Executor is the a2a-go v0.3 AgentExecutor implementation which delegates to [v2.Executor]. It writes the events
// of the stream [v2.Executor] yields, in their v0.3 form: by default the new stream when the request's
// X-A2A-Extensions header lists [v2.ADKExtensionURI], and the legacy stream otherwise ([ExecutorConfig.Stream]).
//
// A run that ends waiting for input ends with an input-required status update, or with an auth-required one when
// it waits for a credential request, and either is marked final. On the legacy stream the run waits for a
// credential request when any function call of the final status message marked adk_is_long_running calls
// adk_request_credential; on the new stream, when the last function call of that message does. The status
// updates the AfterEvent and AfterAgent hooks of [ExecutorConfig.ExecuteInterceptors] and
// [ExecutorConfig.AfterExecuteCallback] receive follow the same rule.
type Executor struct {
	impl   *v2.Executor
	stream StreamMode
}

// NewExecutor creates an initialized [Executor] instance.
func NewExecutor(config ExecutorConfig) *Executor {
	v1Config := v2.ExecutorConfig{
		RunnerConfig:       config.RunnerConfig,
		RunConfig:          config.RunConfig,
		OutputMode:         config.OutputMode,
		Stream:             config.Stream,
		ExposeErrorDetails: config.ExposeErrorDetails,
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
			requestsCredential := credentialRule(ctx, config.Stream, ctx.RequestContext().ServiceParams)
			legacyEvent := fromV1StatusUpdate(finalEvent, requestsCredential)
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

	v1Config.A2APartConverter = toV2PartConverter(config.A2APartConverter)

	if config.GenAIPartConverter != nil {
		v1Config.GenAIPartConverter = func(ctx context.Context, adkEvent *session.Event, part *genai.Part) ([]*a2av2.Part, error) {
			legacyParts, err := config.GenAIPartConverter(ctx, adkEvent, part)
			if err != nil {
				return nil, err
			}
			// A nil legacy element maps to a nil v2 element, which the v2
			// consumer rejects.
			return a2av0.ToV1Parts(legacyParts)
		}
	}

	if config.A2AExecutionCleanupCallback != nil {
		v1Config.A2AExecutionCleanupCallback = func(ctx context.Context, execCtx *a2asrvv2.ExecutorContext, subAgentCards []*a2av2.AgentCard, result a2av2.SendMessageResult, cause error) {
			legacyReqCtx := toRequestContext(execCtx)
			legacySubAgentCards := make([]*a2a.AgentCard, len(subAgentCards))
			for i, card := range subAgentCards {
				legacySubAgentCards[i] = a2av0.FromV1AgentCard(card)
			}
			legacyEvent, err := a2av0.FromV1Event(result)
			if err != nil {
				log.Warn(ctx, "failed to convert SendMessageResult to legacy format", "error", err)
				config.A2AExecutionCleanupCallback(ctx, legacyReqCtx, legacySubAgentCards, nil, errors.Join(cause, fmt.Errorf("SendMessageResult conversion failed: %w", err)))
				return
			}
			legacyResult, ok := legacyEvent.(a2a.SendMessageResult)
			if !ok {
				log.Warn(ctx, "conversion result is not a2a.SendMessageResult", "type", fmt.Sprintf("%T", legacyResult))
				config.A2AExecutionCleanupCallback(ctx, legacyReqCtx, legacySubAgentCards, nil, errors.Join(cause, fmt.Errorf("conversion result is not a2a.SendMessageResult: %T", legacyEvent)))
				return
			}
			config.A2AExecutionCleanupCallback(ctx, legacyReqCtx, legacySubAgentCards, legacyResult, cause)
		}
	}

	if config.RequestConverter != nil {
		v1Config.RequestConverter = func(ctx context.Context, execCtx *a2asrvv2.ExecutorContext, _ v2.A2APartConverter) (RunRequest, error) {
			return config.RequestConverter(ctx, toRequestContext(execCtx), config.A2APartConverter)
		}
	}

	if config.ADKEventConverterProvider != nil {
		v1Config.ADKEventConverterProvider = func(ctx context.Context, task a2av2.TaskInfo, _ v2.GenAIPartConverter) (v2.ADKEventConverter, error) {
			legacyTask := a2a.TaskInfo{TaskID: a2a.TaskID(task.TaskID), ContextID: task.ContextID}
			convert, err := config.ADKEventConverterProvider(ctx, legacyTask, config.GenAIPartConverter)
			if err != nil || convert == nil {
				// A nil converter goes on as nil, so that the v2 executor reports it.
				return nil, err
			}
			return func(ctx context.Context, adkEvent *session.Event) ([]a2av2.Event, error) {
				legacyEvents, err := convert(ctx, adkEvent)
				if err != nil {
					return nil, err
				}
				// A nil element converts to a nil element, which the v2 executor rejects.
				events := make([]a2av2.Event, len(legacyEvents))
				for i, legacyEvent := range legacyEvents {
					if events[i], err = a2av0.ToV1Event(legacyEvent); err != nil {
						return nil, err
					}
				}
				return events, nil
			}, nil
		}
	}

	if config.LegacyEventConverter != nil {
		v1Config.LegacyEventConverter = func(ctx v2.InterceptorContext, adkEvent *session.Event, _ v2.GenAIPartConverter) ([]a2av2.Event, error) {
			legacyEvents, err := config.LegacyEventConverter(interceptorContextWrapper{ctx}, adkEvent, config.GenAIPartConverter)
			if err != nil {
				return nil, err
			}
			// A nil element converts to a nil element, which the v2 executor rejects.
			events := make([]a2av2.Event, len(legacyEvents))
			for i, legacyEvent := range legacyEvents {
				if events[i], err = a2av0.ToV1Event(legacyEvent); err != nil {
					return nil, err
				}
			}
			return events, nil
		}
	}

	v1Config.ExecuteInterceptors = toV2Interceptors(config.ExecuteInterceptors, config.Stream)

	return &Executor{impl: v2.NewExecutor(v1Config), stream: config.Stream}
}

// toV2Interceptors adapts each v0.3 interceptor to the v2 form for an executor of the given stream mode. It returns
// nil for an empty list.
func toV2Interceptors(list []ExecuteInterceptor, stream StreamMode) []v2.ExecuteInterceptor {
	if len(list) == 0 {
		return nil
	}
	out := make([]v2.ExecuteInterceptor, len(list))
	for i, it := range list {
		out[i] = toV2Interceptor(it, stream)
	}
	return out
}

// toV2Interceptor adapts the hooks of a v0.3 interceptor to the v2 form, converting their arguments and results;
// stream is the executor's stream mode, which decides the credential rule of the status updates the hooks receive.
// A nil hook stays nil, and a nil result or element goes on as nil, so that the v2 executor reports it.
func toV2Interceptor(it ExecuteInterceptor, stream StreamMode) v2.ExecuteInterceptor {
	var out v2.ExecuteInterceptor
	if hook := it.BeforeAgent; hook != nil {
		out.BeforeAgent = func(ctx context.Context, execCtx *a2asrvv2.ExecutorContext) (*a2asrvv2.ExecutorContext, error) {
			res, err := hook(ctx, toRequestContext(execCtx))
			if err != nil || res == nil {
				return nil, err
			}
			return toExecutorContext(ctx, res)
		}
	}
	if hook := it.AfterEvent; hook != nil {
		out.AfterEvent = func(ctx v2.InterceptorContext, event a2av2.Event, adkEvent *session.Event) ([]a2av2.Event, error) {
			legacyEvent, err := toLegacyEvent(event, credentialRule(ctx, stream, ctx.RequestContext().ServiceParams))
			if err != nil {
				return nil, err
			}
			legacyEvents, err := hook(interceptorContextWrapper{ctx}, legacyEvent, adkEvent)
			if err != nil {
				return nil, err
			}
			events := make([]a2av2.Event, len(legacyEvents))
			for i, e := range legacyEvents {
				if events[i], err = a2av0.ToV1Event(e); err != nil {
					return nil, err
				}
			}
			return events, nil
		}
	}
	if hook := it.AfterAgent; hook != nil {
		out.AfterAgent = func(ctx v2.InterceptorContext, finalEvent *a2av2.TaskStatusUpdateEvent) (*a2av2.TaskStatusUpdateEvent, error) {
			requestsCredential := credentialRule(ctx, stream, ctx.RequestContext().ServiceParams)
			res, err := hook(interceptorContextWrapper{ctx}, fromV1StatusUpdate(finalEvent, requestsCredential))
			if err != nil || res == nil {
				return nil, err
			}
			return a2av0.ToV1TaskStatusUpdateEvent(res)
		}
	}
	return out
}

// withV2CallContext returns ctx with a v2 call context built from execCtx's service parameters, carrying the
// authenticated user of execCtx, and that call context.
func withV2CallContext(ctx context.Context, execCtx *a2asrvv2.ExecutorContext) (context.Context, *a2asrvv2.CallContext) {
	ctx, callCtx := a2asrvv2.NewCallContext(ctx, execCtx.ServiceParams)
	if execCtx.User.Authenticated {
		callCtx.User = a2asrvv2.NewAuthenticatedUser(execCtx.User.Name, execCtx.User.Attributes)
	}
	return ctx, callCtx
}

// reportActivatedExtensions activates on the v0.3 extensions every extension the v2 call context activated. A nil
// to does nothing. Activating twice is a no-op, so it may run after every event.
func reportActivatedExtensions(from *a2asrvv2.CallContext, to *a2asrv.Extensions) {
	if to == nil {
		return
	}
	for _, uri := range from.Extensions().ActivatedURIs() {
		to.Activate(&a2a.AgentExtension{URI: uri})
	}
}

// requestsADKExtension reports whether params lists [v2.ADKExtensionURI], read by a2a-go's v2
// [a2asrvv2.Extensions.Requested], the parser [v2.Executor] reads the same parameters with.
func requestsADKExtension(ctx context.Context, params *a2asrvv2.ServiceParams) bool {
	_, callCtx := a2asrvv2.NewCallContext(ctx, params)
	return callCtx.Extensions().Requested(&a2av2.AgentExtension{URI: v2.ADKExtensionURI})
}

// newStreamRuns reports whether [v2.Executor] runs its new stream for mode and params: always for [StreamNew], for
// [StreamByExtension] when params lists [v2.ADKExtensionURI], and never otherwise.
func newStreamRuns(ctx context.Context, mode StreamMode, params *a2asrvv2.ServiceParams) bool {
	switch mode {
	case StreamNew:
		return true
	case StreamByExtension:
		return requestsADKExtension(ctx, params)
	}
	return false
}

// credentialRule returns the predicate that decides whether a paused task waits for a credential request, by the
// rule of the stream [v2.Executor] runs for mode and params.
func credentialRule(ctx context.Context, mode StreamMode, params *a2asrvv2.ServiceParams) func(*a2av2.Message) bool {
	if newStreamRuns(ctx, mode, params) {
		return lastCallRequestsCredential
	}
	return longRunningCallRequestsCredential
}

// toV2PartConverter adapts a v0.3 part converter to the v2 form. It returns nil for a nil converter.
func toV2PartConverter(convert A2APartConverter) v2.A2APartConverter {
	if convert == nil {
		return nil
	}
	return func(ctx context.Context, a2aEvent a2av2.Event, part *a2av2.Part) ([]*genai.Part, error) {
		legacyEvent, err := a2av0.FromV1Event(a2aEvent)
		if err != nil {
			return nil, fmt.Errorf("a2a event conversion failed: %w", err)
		}
		return convert(ctx, legacyEvent, a2av0.FromV1Part(part))
	}
}

// fromV1StatusUpdate is [a2av0.FromV1TaskStatusUpdateEvent], except that an input-required update whose message
// requestsCredential reports as a credential request becomes auth-required, and an auth-required update is marked
// final. [v2.Executor] ends such a run input-required, because the a2a-go v2 server ends an execution only at a
// terminal or input-required event; a v0.3 server ends it at any update marked final, so the v0.3 stream carries
// auth-required for a credential request. The v0.3 conversion marks only terminal and input-required updates final.
func fromV1StatusUpdate(event *a2av2.TaskStatusUpdateEvent, requestsCredential func(*a2av2.Message) bool) *a2a.TaskStatusUpdateEvent {
	legacyEvent := a2av0.FromV1TaskStatusUpdateEvent(event)
	if legacyEvent == nil {
		return nil
	}
	if event.Status.State == a2av2.TaskStateInputRequired && requestsCredential(event.Status.Message) {
		legacyEvent.Status.State = a2a.TaskStateAuthRequired
	}
	if legacyEvent.Status.State == a2a.TaskStateAuthRequired {
		legacyEvent.Final = true
	}
	return legacyEvent
}

// dataPartTypeKey is adk_type, the metadata key whose value names the kind of ADK data a data part holds.
var dataPartTypeKey = v2.ToA2AMetaKey("type")

// lastCallRequestsCredential reports whether the last function-call data part of msg calls adk_request_credential:
// the new stream's rule for a paused task. msg may be nil.
func lastCallRequestsCredential(msg *a2av2.Message) bool {
	if msg == nil {
		return false
	}
	for _, part := range slices.Backward(msg.Parts) {
		if part.Meta()[dataPartTypeKey] != "function_call" {
			continue
		}
		if data, ok := part.Data().(map[string]any); ok {
			return data["name"] == toolauth.RequestCredentialFunctionCallName
		}
	}
	return false
}

// dataPartLongRunningKey is adk_is_long_running, the metadata key that marks a function-call data part as a
// long-running call.
var dataPartLongRunningKey = v2.ToA2AMetaKey("is_long_running")

// longRunningCallRequestsCredential reports whether any function-call data part of msg marked adk_is_long_running
// calls adk_request_credential: the legacy stream's rule for a paused task. msg may be nil.
func longRunningCallRequestsCredential(msg *a2av2.Message) bool {
	if msg == nil {
		return false
	}
	for _, part := range msg.Parts {
		meta := part.Meta()
		if meta[dataPartTypeKey] != "function_call" || meta[dataPartLongRunningKey] != true {
			continue
		}
		if data, ok := part.Data().(map[string]any); ok && data["name"] == toolauth.RequestCredentialFunctionCallName {
			return true
		}
	}
	return false
}

// toLegacyEvent is [a2av0.FromV1Event], with status updates converted by [fromV1StatusUpdate] with
// requestsCredential.
func toLegacyEvent(event a2av2.Event, requestsCredential func(*a2av2.Message) bool) (a2a.Event, error) {
	if statusUpdate, ok := event.(*a2av2.TaskStatusUpdateEvent); ok {
		return fromV1StatusUpdate(statusUpdate, requestsCredential), nil
	}
	return a2av0.FromV1Event(event)
}

// Execute runs the agent for the given request, writing resulting events to the queue, as [v2.Executor.Execute]
// yields them; an error it yields is returned and nothing more is written. The request's X-A2A-Extensions header
// reaches [v2.Executor.Execute] as its A2A-Extensions service parameter, which selects the stream.
//
// Execute activates on the [a2asrv.CallContext] in ctx the extensions [v2.Executor.Execute] activates:
// [v2.ADKExtensionURI] when the new stream runs for a request whose X-A2A-Extensions header lists it. When
// [ExecutorConfig.Stream] is not one of the three stream modes, Execute returns an "unknown stream mode" error and
// writes no event. A status update is written with Final set when its state is terminal, input-required or
// auth-required; an input-required update is written as auth-required by the credential rule of the stream that
// ran, as [Executor] describes.
//
// A request without a message, a task ID or a context ID makes Execute return the error of [v2.Executor.Execute],
// which wraps [a2av2.ErrInvalidParams] of a2a-go v2, not [a2a.ErrInvalidParams] of a2a-go v0.3.
func (e *Executor) Execute(ctx context.Context, reqCtx *a2asrv.RequestContext, queue eventqueue.Queue) error {
	execCtx, err := toExecutorContext(ctx, reqCtx)
	if err != nil {
		return err
	}

	extensions, _ := a2asrv.ExtensionsFrom(ctx)
	ctx, v2CallCtx := withV2CallContext(ctx, execCtx)
	ctx = cancelqueue.WithQueue(ctx, queue)
	requestsCredential := credentialRule(ctx, e.stream, execCtx.ServiceParams)

	for event, err := range e.impl.Execute(ctx, execCtx) {
		reportActivatedExtensions(v2CallCtx, extensions)
		if err != nil {
			return err
		}
		legacyEvent, lErr := toLegacyEvent(event, requestsCredential)
		if lErr != nil {
			return lErr
		}
		if err := queue.Write(ctx, legacyEvent); err != nil {
			return err
		}
	}
	reportActivatedExtensions(v2CallCtx, extensions)

	return nil
}

// Cancel cancels the in-progress execution for the given request, writing any
// resulting events to the queue. A request without a task ID returns the error
// of [v2.Executor.Cancel], which wraps [a2av2.ErrInvalidParams] of a2a-go v2,
// not [a2a.ErrInvalidParams] of a2a-go v0.3, and writes no event.
func (e *Executor) Cancel(ctx context.Context, reqCtx *a2asrv.RequestContext, queue eventqueue.Queue) error {
	v2ReqCtx, err := toExecutorContext(ctx, reqCtx)
	if err != nil {
		return err
	}
	ctx = cancelqueue.WithQueue(ctx, queue)

	for event, err := range e.impl.Cancel(ctx, v2ReqCtx) {
		if err != nil {
			return err
		}
		// Cancel yields only a canceled update, which no credential rule reads.
		legacyEvent, lErr := toLegacyEvent(event, lastCallRequestsCredential)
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

	v2Event, err := a2av0.ToV1Event(result)
	if err != nil {
		log.Warn(ctx, "failed to convert result to v2 event", "error", err)
		return
	}

	v2Result, ok := v2Event.(a2av2.SendMessageResult)
	if !ok {
		log.Warn(ctx, "converted event is not SendMessageResult", "type", fmt.Sprintf("%T", v2Event))
		return
	}

	e.impl.Cleanup(ctx, execCtx, v2Result, cause)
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

type interceptorContextWrapper struct {
	v2.InterceptorContext
}

func (w interceptorContextWrapper) RequestContext() *a2asrv.RequestContext {
	return toRequestContext(w.InterceptorContext.RequestContext())
}

func (w interceptorContextWrapper) v2Context() v2.InterceptorContext {
	return w.InterceptorContext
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
		ServiceParams: a2av0.ToServiceParams(reqMeta),
	}, nil
}
