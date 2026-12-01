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
	"errors"
	"fmt"
	"iter"
	"slices"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/log"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/internal/cancelqueue"
	"google.golang.org/adk/v2/session"
)

// BeforeExecuteCallback is the callback which will be called before an execution is started.
type BeforeExecuteCallback func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) (context.Context, error)

// AfterEventCallback is the callback which will be called after an ADK event is converted to an A2A event.
type AfterEventCallback func(ctx ExecutorContext, event *session.Event, processed *a2a.TaskArtifactUpdateEvent) error

// AfterExecuteCallback is the callback which will be called after an execution resolved into a completed or failed task.
type AfterExecuteCallback func(ctx ExecutorContext, finalEvent *a2a.TaskStatusUpdateEvent, err error) error

// A2APartConverter is a custom converter for converting one A2A part to the GenAI parts that replace it.
// The returned parts are used in order. A nil or empty result drops the part. A result that holds a nil
// part fails the conversion with an error that names the index of the source part and of the nil element.
// To keep the default conversion for a part, return [ToGenAIParts] of a slice holding only that part; it
// drops a part that carries nothing.
//
// ctx is never nil. An error fails the whole conversion, whatever parts are returned with it. When the
// part's metadata adk_is_long_running is true, the id of every function call among the parts the
// converter returns is recorded as a long-running tool id.
type A2APartConverter func(ctx context.Context, a2aEvent a2a.Event, part *a2a.Part) ([]*genai.Part, error)

// GenAIPartConverter is a custom converter for converting one GenAI part to the A2A parts that replace it.
// The returned parts are used in order. A nil or empty result drops the part. A result that holds a nil
// part fails the conversion with an error that names the index of the source part and of the nil element.
// To keep the default conversion for a part, return [ToA2AParts] of a slice holding only that part, with
// adkEvent's LongRunningToolIDs.
//
// An error fails the whole conversion, whatever parts are returned with it. adkEvent is the event the part
// belongs to; it is nil only when code that received the converter calls it without an event. ADK sets
// metadata on the returned parts, such as the long-running flag of a function call, so a converter must
// return parts it does not share.
type GenAIPartConverter func(ctx context.Context, adkEvent *session.Event, part *genai.Part) ([]*a2a.Part, error)

// A2AExecutionCleanupCallback is a callback which will be called after an execution or cancellation has completed or failed.
type A2AExecutionCleanupCallback func(ctx context.Context, reqCtx *a2asrv.ExecutorContext, subAgentCards []*a2a.AgentCard, result a2a.SendMessageResult, cause error)

// OutputMode controls how artifacts are produced.
type OutputMode string

const (
	// OutputArtifactPerRun produces a single artifact per [runner.Runner.Run].
	OutputArtifactPerRun OutputMode = "artifact-per-run"
	// OutputArtifactPerEvent produces an artifact per non-partial [session.Event].
	// While agent is emitting events an artifact is build incrementally (parts are append to it).
	// The next partial event replaces accumulated contents and seals the artifact, meaning
	// the next event from this agent will create a new artifact.
	OutputArtifactPerEvent OutputMode = "artifact-per-event"
)

// StreamMode selects the stream of A2A events [Executor.Execute] yields for a request.
//
// The legacy stream publishes one working status update per converted ADK event, keeps the task result
// (the highest-priority state and its message) across the run, and ends with one artifact holding the last
// working message followed by a completed update, or with one final update in the kept state. The new stream
// publishes one artifact update per event and one final status update, and writes [ADKExtensionURI] on the
// Task, every status update and every artifact update. Clients choose how to read a response from that key.
//
// A request lists an extension when the extension's URI is one of the URIs of its A2A-Extensions service
// parameter, each value of which is a comma-separated list with surrounding spaces and tabs ignored, as
// [a2asrv.Extensions.Requested] reads it.
//
// EXPERIMENTAL: StreamMode is experimental; its API and behavior may change or be removed in a later version.
type StreamMode string

const (
	// StreamByExtension runs the new stream when the request lists [ADKExtensionURI] among its requested
	// extensions, and activates the extension on the call; otherwise it runs the legacy stream.
	//
	// EXPERIMENTAL: StreamByExtension is experimental; its API and behavior may change or be removed in a later version.
	StreamByExtension StreamMode = ""

	// StreamLegacy runs the legacy stream for every request and never activates the extension.
	//
	// EXPERIMENTAL: StreamLegacy is experimental; its API and behavior may change or be removed in a later version.
	StreamLegacy StreamMode = "legacy"

	// StreamNew runs the new stream for every request, and activates the extension when the request lists it.
	//
	// EXPERIMENTAL: StreamNew is experimental; its API and behavior may change or be removed in a later version.
	StreamNew StreamMode = "new"
)

// Runner is an interface matching [runner.Runner] API.
// It exists to let users use custom runner implementations with A2A agent executor.
type Runner interface {
	// Run runs the agent for the given user input, yielding events from agents.
	Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error]
}

// AbortableRunner is an optional interface that a [Runner] may implement to
// receive a task-cancellation abort signal from [Executor].
//
// ctx is non-nil and decoupled from the execution context's cancellation via
// [context.WithoutCancel] so session persistence and plugins can finish during
// abort. abort is a non-nil receive-only channel closed when the execution is
// aborted or externally canceled. RunWithAbort yields the invocation's events,
// stops agent and tool work promptly when abort closes, seals open calls if
// supported, and ends its iterator. If the runner yields an error wrapping
// [context.Canceled] after abort closes while the execution's own context is
// still live, [Executor] treats it as a clean abort stop. Implementations must
// be safe for concurrent calls across distinct tasks on a shared [Executor].
type AbortableRunner interface {
	RunWithAbort(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, abort <-chan struct{}) iter.Seq2[*session.Event, error]
}

// ErrTaskAlreadyRunning is returned by [Executor.Execute] when another
// execution with the same task ID is already active on the same [Executor].
// Callers match it with [errors.Is].
var ErrTaskAlreadyRunning = errors.New("task already running")

// RunnerProvider is a [Runner] factory function. The provided plugin must be installed in the returned [Runner] for
// callbacks taking [ExecutorContext] to work correctly.
type RunnerProvider func(ctx context.Context, reqCtx *a2asrv.ExecutorContext, plugin *plugin.Plugin) (RunnerConfig, Runner, error)

// RunnerConfig is part of the runner configuration executor code depends on.
// Custom [RunnerProvider] needs to return it back to callers.
type RunnerConfig struct {
	// AppName is the name of the application used in [session.Service] keys and A2A event metadata.
	AppName string
	// Agent is the root agent.
	Agent agent.Agent
	// SessionService is the session service to use.
	SessionService session.Service
	// ArtifactService is the artifact service of this runner, or nil when no artifact storage is configured.
	ArtifactService artifact.Service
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

	// BeforeExecuteCallback is the callback which will be called before an execution is started, after the
	// [ExecuteInterceptor.BeforeAgent] hooks and the runner provider ran, with the request the hooks returned.
	// It can be used to instrument a context or prevent the execution by returning an error.
	BeforeExecuteCallback BeforeExecuteCallback

	// AfterEventCallback is the callback which will be called after an ADK event is successfully converted to an A2A event.
	// This gives an opportunity to enrich the event with additional metadata or abort the execution by returning an error.
	// It runs for each converted artifact update of either stream; the legacy stream's default converter makes none.
	// On the new stream the update it receives already carries [ADKExtensionURI], and the update is published as the
	// callback and the [ExecuteInterceptor.AfterEvent] hooks leave it, so a callback that replaces the metadata
	// removes the key.
	// The callback is not invoked for errors originating from ADK or event processing. Such errors are converted to
	// TaskStatusUpdateEvent-s with TaskStateFailed state. If needed these can be intercepted using AfterExecuteCallback.
	AfterEventCallback AfterEventCallback

	// AfterExecuteCallback is the callback which will be called after an execution resolved into a completed or failed task.
	// This gives an opportunity to enrich the event with additional metadata or log it. It receives the final event
	// as it will be published: on a normal end with [ExecuteInterceptor.AfterAgent] hooks, the event the hooks returned.
	AfterExecuteCallback AfterExecuteCallback

	// A2APartConverter converts each A2A part of a request to the GenAI parts that replace it, in order.
	// A nil or empty result drops the part. Nil means the default conversion, [ToGenAIParts].
	// See [A2APartConverter].
	A2APartConverter A2APartConverter

	// GenAIPartConverter converts each GenAI part of an agent event to the A2A parts that replace it, in
	// order. A nil or empty result drops the part. Nil means the default conversion, [ToA2AParts].
	// See [GenAIPartConverter].
	GenAIPartConverter GenAIPartConverter

	// OutputMode controls how artifacts are produced on the new stream. Can be [OutputArtifactPerRun] or
	// [OutputArtifactPerEvent]. Defaults to [OutputArtifactPerRun]. The legacy stream does not read it.
	OutputMode OutputMode

	// A2AExecutionCleanupCallback is a callback which will be called after an execution or cancellation has completed or failed.
	// If not provided, the default behavior is to log the failure cause, if any.
	A2AExecutionCleanupCallback A2AExecutionCleanupCallback

	// ExposeErrorDetails controls whether raw error details from a failed agent run
	// are sent to the peer in the final failed task status message.
	// When false (the default), a generic message ("agent run failed") is sent to
	// avoid exposing internal details across trust domains. The original error is
	// logged server-side and passed to AfterExecuteCallback.
	//
	// Note that this only applies to task status updates. Errors yielded directly by
	// Execute (such as a failing RunnerProvider or BeforeExecuteCallback) are delivered
	// as transport-level JSON-RPC errors; use [a2asrv.NewErrorSanitizer] to sanitize those.
	ExposeErrorDetails bool

	// RequestConverter replaces the default conversion of the A2A request into a run request.
	// Nil means [DefaultRequestConverter] over RunConfig. When set, RunConfig is not read by the executor.
	//
	// EXPERIMENTAL: ExecutorConfig.RequestConverter is experimental; its API and behavior may change or be removed in a later version.
	RequestConverter RequestConverter

	// ADKEventConverterProvider replaces the default conversion of ADK events to artifact updates on the new
	// stream. Nil means the default: one artifact update per event with parts, shaped by OutputMode. When set,
	// OutputMode is not read for the run. The legacy stream does not read it; see LegacyEventConverter.
	//
	// EXPERIMENTAL: ExecutorConfig.ADKEventConverterProvider is experimental; its API and behavior may change or be removed in a later version.
	ADKEventConverterProvider ADKEventConverterProvider

	// ExecuteInterceptors lists the interceptors whose hooks run in every execution, in the order of
	// [ExecuteInterceptor]. Nil or empty means none, and the executor behaves as without the field; an entry may be
	// the zero value. [NewExecutor] copies the slice, so later changes to it do not reach the executor.
	//
	// The interceptors run beside the callbacks. The BeforeAgent hooks run before the runner provider and
	// BeforeExecuteCallback. On each converted artifact update AfterEventCallback runs before the AfterEvent hooks
	// and never sees their output. AfterExecuteCallback receives the final update the AfterAgent hooks returned, and
	// when an AfterAgent hook is configured the update it leaves is published as it is, so on the new stream a callback
	// that replaces the metadata removes [ADKExtensionURI]. Cancel and Cleanup run no hook.
	//
	// EXPERIMENTAL: ExecutorConfig.ExecuteInterceptors is experimental; its API and behavior may change or be removed in a later version.
	ExecuteInterceptors []ExecuteInterceptor

	// Stream selects the stream Execute yields; the zero value selects it per request by the requested
	// extensions. Set it to [StreamNew] to keep the stream this executor yielded for every request before
	// the legacy stream existed. Any value other than the three constants makes Execute yield an
	// "unknown stream mode" error, naming the value, and no event.
	//
	// EXPERIMENTAL: ExecutorConfig.Stream is experimental; its API and behavior may change or be removed in a later version.
	Stream StreamMode

	// LegacyEventConverter replaces [LegacyEventToA2AEvents] on the legacy stream. Nil means
	// LegacyEventToA2AEvents. The new stream does not read it; ADKEventConverterProvider and OutputMode
	// apply to the new stream only.
	//
	// EXPERIMENTAL: ExecutorConfig.LegacyEventConverter is experimental; its API and behavior may change or be removed in a later version.
	LegacyEventConverter LegacyEventConverter
}

var _ a2asrv.AgentExecutor = (*Executor)(nil)

// Executor invokes an ADK agent and translates [session.Event]-s to [a2a.Event]-s. Each execution yields one of two
// streams, chosen by [ExecutorConfig.Stream]: by default the new stream when the request lists [ADKExtensionURI]
// among its requested extensions, and the legacy stream otherwise.
//
// An error event is a session.Event with a non-empty error code or error message. Both streams fail the task
// only for an error event the run has not recovered from. An error event of a sub-agent or nested workflow
// node, one whose NodeInfo.Path has more than one segment, is recovered when a later event of the run is a
// successful result on the same branch or on an enclosing one. The empty branch encloses every branch, and
// branch "a" encloses "a.b" but not "ab". A successful result is a final event that is not authored by the user,
// not partial, not an error event, and carries a node output or a part that is not a thought and holds
// non-blank text, inline data or file data. An error event of the root agent or root node, one without NodeInfo
// or with a node path of at most one segment, is never recovered.
//
// The legacy stream follows these rules:
//   - If the input doesn't reference any a2a.Task, produce a Task with TaskStateSubmitted state and no metadata.
//   - Right before runner.Runner invocation, produce TaskStatusUpdateEvent with TaskStateWorking.
//   - For every session.Event produce the status updates of [ExecutorConfig.LegacyEventConverter], by default
//     [LegacyEventToA2AEvents], each in TaskStateWorking. Keep the task result: the highest-priority non-failure
//     state among them (a credential request, then another long-running call) and the message of the update
//     that set it. Keep the TaskStateFailed updates apart, as failures.
//   - After the last session.Event, drop every failure that reports an error event the run recovered from. A
//     failure reported for a session.Event that is not an error event is never dropped. When a failure remains,
//     produce one TaskStatusUpdateEvent with TaskStateFailed and the message of the last remaining failure.
//   - Otherwise, when the task result is working and its message has parts, produce a
//     TaskArtifactUpdateEvent{LastChunk=true} holding those parts and then a TaskStatusUpdateEvent with
//     TaskStateCompleted. Otherwise produce one TaskStatusUpdateEvent in the kept state with the kept message,
//     TaskStateCompleted for working and TaskStateInputRequired for a credential request. The v0.3 executor of
//     package server/adka2a reports a run paused on any long-running adk_request_credential call as
//     TaskStateAuthRequired.
//
// The new stream follows these rules:
//   - If the input doesn't reference any a2a.Task, produce a Task with TaskStateSubmitted state.
//   - Right before runner.Runner invocation, produce TaskStatusUpdateEvent with TaskStateWorking.
//   - For every session.Event produce a TaskArtifactUpdateEvent{Append=true} with transformed parts, or the events
//     of [ExecutorConfig.ADKEventConverterProvider] when it is set.
//   - After the last session.Event is processed produce an empty TaskArtifactUpdateEvent{Append=true} with LastChunk=true,
//     if at least one artifact update was produced during the run.
//   - If an error event is left unresolved at the end of the run, produce the TaskStatusUpdateEvent with
//     TaskStateFailed of the first of them.
//     Else if there was an LLMResponse with long-running tool invocation, produce a TaskStatusUpdateEvent with
//     TaskStateInputRequired, also when the invocation is an adk_request_credential call: the a2a-go v2 server
//     ends an execution only at a terminal or input-required event. The v0.3 executor of package server/adka2a
//     reports a run whose last such invocation is an adk_request_credential call as TaskStateAuthRequired.
//     Else produce a TaskStatusUpdateEvent with TaskStateCompleted.
//
// On the new stream the Task and every status update carry the invocation metadata of the run (adk_app_name,
// adk_user_id and adk_session_id) once the request is converted, and the Task, every status update and every
// artifact update carry [ADKExtensionURI]. On the legacy stream the
// working update, every converted event and the final events carry the invocation metadata, and no event carries
// ADKExtensionURI.
type Executor struct {
	config      ExecutorConfig
	activeTasks activeTaskRegistry
}

// NewExecutor creates an initialized [Executor] instance.
func NewExecutor(config ExecutorConfig) *Executor {
	if config.RunnerProvider == nil {
		config.RunnerProvider = newDefaultRunnerProvider(config.RunnerConfig)
	}
	config.ExecuteInterceptors = slices.Clone(config.ExecuteInterceptors)
	return &Executor{config: config}
}

// Execute runs the agent for the given request and yields the events of one stream, chosen by
// [ExecutorConfig.Stream]: by default the new stream when the request lists [ADKExtensionURI] among its
// requested extensions, which Execute then activates on the [a2asrv.CallContext], and the legacy stream otherwise.
//
// On both streams a request without a message, a task ID or a context ID yields an error ("message not
// provided", "task ID not provided", "context ID not provided") that wraps [a2a.ErrInvalidParams], and no
// event. Then, when
// [ExecutorConfig.Stream] is not one of its three constants, Execute yields an "unknown stream mode" error
// naming the value and no event, runs no hook and activates nothing. Then the [ExecuteInterceptor.BeforeAgent]
// hooks of [ExecutorConfig.ExecuteInterceptors] run, and the check runs again on the request they returned, which
// every later step reads.
//
// Legacy stream. A new task first gets a submitted Task holding the request message and no metadata. Every
// later event of the stream carries that task ID and context ID. Then the runner provider and
// [ExecutorConfig.BeforeExecuteCallback] run, and the check runs again: a request the callback left without a
// message, a task ID or a context ID, or whose task ID or context ID it changed, ends the run with a failed
// update. Then the request conversion and the session resolution run (the session is found, or created with
// an empty state). A continuation of an input-required or auth-required task that does not answer every pending
// function call, as [HandleInputRequired] defines them, ends with its reply in the task's own state: the reply is
// the only event of the execution, its metadata holds adk_app_name, adk_user_id and adk_session_id (the resolved
// session ID) and no [ADKExtensionURI], and it is yielded as built, without passing the AfterEvent or AfterAgent
// hooks or [ExecutorConfig.AfterExecuteCallback]; the agent does not run. When [HandleInputRequired] cannot parse
// the stored status message, Execute yields its error and publishes nothing more. Otherwise a working update
// carrying adk_app_name, adk_user_id and adk_session_id follows, and every ADK event is converted by
// [ExecutorConfig.LegacyEventConverter]; each converted event passes [ExecutorConfig.AfterEventCallback]
// (artifact updates) and the AfterEvent hooks, and each status update they return is recorded and published in
// state working. At the end, when the recorded state is working and its message has parts, an artifact update
// with those parts (a new artifact ID, LastChunk set) precedes a completed update; otherwise one update in the
// recorded state is published, working becoming completed and auth-required becoming input-required, with the
// recorded message. Both final events carry the invocation keys and, when the runner yielded an event, the
// adk_invocation_id, adk_author and adk_event_id of the last one, empty values included. The final status
// update passes the [ExecuteInterceptor.AfterAgent] hooks and then [ExecutorConfig.AfterExecuteCallback]. A
// failure after the submitted Task publishes one failed update holding the failure's text and no metadata. No
// event of this stream carries [ADKExtensionURI].
//
// New stream. The runner provider runs next, then [ExecutorConfig.BeforeExecuteCallback], which may replace the
// request, and the check runs again after it.
//
// The request is converted by [ExecutorConfig.RequestConverter], or by [DefaultRequestConverter] over
// [ExecutorConfig.RunConfig] when it is nil: by default the agent gets the request message converted to content
// with role "user", whatever the role of the A2A message, the session id is the request's context id, and the
// user id is the name of the caller when the [a2asrv.CallContext] holds an authenticated [a2asrv.User] with a
// non-empty name, and "A2A_USER_" followed by the context id otherwise. Then the session is resolved (found, or
// created when missing), the Task is yielded for a new task, and the working status update follows. A
// continuation of an input-required or auth-required task that does not answer every pending function call ends
// with the reply of [HandleInputRequired] in the task's own state, and the agent does not run.
//
// Each A2A event converted from an ADK event passes [ExecutorConfig.AfterEventCallback] (an artifact update) and
// then the [ExecuteInterceptor.AfterEvent] hooks, and what the hooks return is published in its place. On a normal
// end the final status update passes the [ExecuteInterceptor.AfterAgent] hooks and then
// [ExecutorConfig.AfterExecuteCallback].
//
// On both streams a cancellation (the context is done, or a failure wraps [context.Canceled]) is yielded as an
// error and no failed status update is published.
func (e *Executor) Execute(ctx context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		if err := requireRequest(execCtx); err != nil {
			yield(nil, err)
			return
		}
		newStream, err := e.selectsNewStream(ctx)
		if err != nil {
			yield(nil, err)
			return
		}
		run := e.executeLegacy
		if newStream {
			run = e.executeNew
		}
		for event, err := range run(ctx, execCtx) {
			if !yield(event, err) {
				return
			}
		}
	}
}

// selectsNewStream reports whether the stream mode and the requested extensions of ctx select the new stream.
// It returns an error for a mode that is not one of the three constants.
func (e *Executor) selectsNewStream(ctx context.Context) (bool, error) {
	switch e.config.Stream {
	case StreamByExtension:
		return extensionRequested(ctx), nil
	case StreamLegacy:
		return false, nil
	case StreamNew:
		return true, nil
	}
	return false, fmt.Errorf("unknown stream mode %q", e.config.Stream)
}

// executeNew yields the new stream of one execution, as [Executor.Execute] describes it.
func (e *Executor) executeNew(ctx context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		raw := yield
		yield = withADKExtensionMeta(yield)

		if err := requireRequest(execCtx); err != nil {
			yield(nil, err)
			return
		}
		activateExtension(ctx)

		// The new variable keeps the caller's pointer out of reach, so every step below reads the hooks' request.
		execCtx, err := runBeforeAgent(ctx, e.config.ExecuteInterceptors, execCtx)
		if err == nil {
			err = requireRequest(execCtx)
		}
		if err != nil {
			yield(nil, err)
			return
		}

		executorPlugin, err := newExecutorPlugin()
		if err != nil {
			yield(nil, fmt.Errorf("failed to create a2a-executor plugin: %w", err))
			return
		}

		cfg, r, err := e.config.RunnerProvider(ctx, execCtx, executorPlugin.plugin)
		if err != nil {
			yield(nil, fmt.Errorf("failed to create a runner: %w", err))
			return
		}
		execQueue, hasExecQueue := cancelqueue.FromContext(ctx)
		if e.config.BeforeExecuteCallback != nil {
			ctx, err = e.config.BeforeExecuteCallback(ctx, execCtx)
			if err != nil {
				yield(nil, fmt.Errorf("before execute: %w", err))
				return
			}
			if ctx == nil {
				yield(nil, fmt.Errorf("before execute: callback returned nil context"))
				return
			}
		}
		if err := requireRequest(execCtx); err != nil {
			yield(nil, err)
			return
		}

		activeRun, err := e.activeTasks.start(execCtx.TaskID, execQueue, hasExecQueue)
		if err != nil {
			yield(nil, err)
			return
		}
		defer e.activeTasks.finish(activeRun)

		run, custom, err := e.convertRequest(ctx, execCtx)
		if err != nil {
			if !custom || isCancellation(ctx, err) {
				yield(nil, err)
				return
			}
			if execCtx.StoredTask == nil && !yield(a2a.NewSubmittedTask(execCtx, execCtx.Message), nil) {
				return
			}
			if !e.config.ExposeErrorDetails {
				log.Warn(ctx, defaultFailedTaskMessage, "error", err)
			}
			yield(toTaskFailedUpdateEvent(execCtx, err, nil, e.config.ExposeErrorDetails), nil)
			return
		}

		meta := newInvocationMeta(cfg, execCtx, run.UserID, run.SessionID)
		sessionID, err := e.resolveSession(ctx, cfg, run.UserID, run.SessionID)
		if err != nil {
			if isCancellation(ctx, err) {
				yield(nil, err)
				return
			}
			if execCtx.StoredTask == nil && !yield(newSubmittedTask(execCtx, meta), nil) {
				return
			}
			if !e.config.ExposeErrorDetails {
				log.Warn(ctx, defaultFailedTaskMessage, "error", err)
			}
			statusEvent := toTaskFailedUpdateEvent(execCtx, err, meta.eventMeta, e.config.ExposeErrorDetails)
			e.writeFinalTaskStatus(newExecutorContext(ctx, meta, executorPlugin, run.Content), yield, nil, statusEvent, err)
			return
		}
		meta.sessionID = sessionID
		meta.eventMeta[ToA2AMetaKey("session_id")] = sessionID

		if execCtx.StoredTask == nil {
			if !yield(newSubmittedTask(execCtx, meta), nil) {
				return
			}
		} else if event, err := HandleInputRequired(execCtx, run.Content); event != nil || err != nil {
			if err != nil {
				yield(nil, err)
				return
			}
			event.Metadata = mergeMeta(nil, meta.eventMeta)
			yield(event, nil)
			return
		}

		event := a2a.NewStatusUpdateEvent(execCtx, a2a.TaskStateWorking, nil)
		event.Metadata = meta.eventMeta
		if !yield(event, nil) {
			return
		}

		var artifactTransform eventToArtifactTransform
		if e.config.OutputMode == OutputArtifactPerEvent {
			artifactTransform = newArtifactMaker(execCtx)
		} else {
			artifactTransform = newLegacyArtifactMaker(execCtx)
		}

		processor := newEventProcessor(execCtx, meta, e.config.GenAIPartConverter, artifactTransform, e.config.ExposeErrorDetails)
		if hasAfterEvent(e.config.ExecuteInterceptors) {
			processor.publishedArtifacts = map[a2a.ArtifactID]bool{}
		}
		executorContext := newExecutorContext(ctx, meta, executorPlugin, run.Content)
		if provider := e.config.ADKEventConverterProvider; provider != nil {
			conv, err := provider(ctx, a2a.TaskInfo{TaskID: execCtx.TaskID, ContextID: execCtx.ContextID}, e.config.GenAIPartConverter)
			if err == nil && conv == nil {
				err = errNoEventConverter
			}
			if err != nil {
				if isCancellation(ctx, err) {
					yield(nil, err)
					return
				}
				e.writeFinalTaskStatus(executorContext, yield, nil, processor.makeTaskFailedEvent(ctx, err, nil), err)
				return
			}
			processor.converter = conv
		}
		e.process(executorContext, r, run.RunConfig, processor, activeRun, yield, raw)
	}
}

// requireRequest returns an error naming the first of the message, the task ID and the context ID that the request
// lacks. The error wraps [a2a.ErrInvalidParams].
func requireRequest(execCtx *a2asrv.ExecutorContext) error {
	switch {
	case execCtx.Message == nil:
		return a2a.NewError(a2a.ErrInvalidParams, "message not provided")
	case execCtx.TaskID == "":
		return a2a.NewError(a2a.ErrInvalidParams, "task ID not provided")
	case execCtx.ContextID == "":
		return a2a.NewError(a2a.ErrInvalidParams, "context ID not provided")
	}
	return nil
}

// convertRequest converts the request with the configured converter, or with the default one; custom reports
// that the configured converter was used. A custom converter's result is validated.
func (e *Executor) convertRequest(ctx context.Context, execCtx *a2asrv.ExecutorContext) (run RunRequest, custom bool, err error) {
	if e.config.RequestConverter == nil {
		run, err = DefaultRequestConverter(e.config.RunConfig)(ctx, execCtx, e.config.A2APartConverter)
		return run, false, err
	}
	run, err = e.config.RequestConverter(ctx, execCtx, e.config.A2APartConverter)
	if err != nil {
		return RunRequest{}, true, err
	}
	return run, true, validateRunRequest(run)
}

func validateRunRequest(run RunRequest) error {
	if run.UserID == "" {
		return errors.New("request converter returned an empty user ID")
	}
	if run.Content == nil {
		return errors.New("request converter returned no content")
	}
	return nil
}

// isCancellation reports whether err, a failure about to be published as a failed status update, is a
// cancellation instead: ctx is done or err wraps [context.Canceled]. A deadline alone is a failure.
func isCancellation(ctx context.Context, err error) bool {
	return ctx.Err() != nil || errors.Is(err, context.Canceled)
}

func newSubmittedTask(execCtx *a2asrv.ExecutorContext, meta invocationMeta) *a2a.Task {
	task := a2a.NewSubmittedTask(execCtx, execCtx.Message)
	task.Metadata = mergeMeta(nil, meta.eventMeta)
	return task
}

// Cancel cancels an in-progress or idle task execution. When execCtx is nil or
// has no task ID it yields only an error, "A2A cancellation must have a task ID",
// that wraps [a2a.ErrInvalidParams].
//
// When an execution for execCtx.TaskID is active on e, Cancel triggers its abort
// signal and waits for the execution to finish cleanup or for ctx to be done. If
// ctx ends first, Cancel yields ctx.Err() with no event while leaving the abort
// signal triggered. Once cleanup completes, Cancel yields one bare
// [a2a.TaskStateCanceled] status update (no message, no metadata) unless the
// execution already yielded terminal [a2a.TaskStateCanceled] on the same target
// queue. When no execution is active for execCtx.TaskID, Cancel immediately
// yields one bare [a2a.TaskStateCanceled] status update. Safe for concurrent use.
func (e *Executor) Cancel(ctx context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		if execCtx == nil || execCtx.TaskID == "" {
			yield(nil, a2a.NewError(a2a.ErrInvalidParams, "A2A cancellation must have a task ID"))
			return
		}

		activeRun := e.activeTasks.get(execCtx.TaskID)
		if activeRun == nil {
			yield(a2a.NewStatusUpdateEvent(execCtx, a2a.TaskStateCanceled, nil), nil)
			return
		}

		activeRun.triggerAbort()
		select {
		case <-activeRun.done:
		case <-ctx.Done():
			yield(nil, ctx.Err())
			return
		}

		cancelQueue, hasCancelQueue := cancelqueue.FromContext(ctx)
		sameQueue := activeRun.matchesCancelQueue(cancelQueue, hasCancelQueue)
		if activeRun.terminalCancelEmitted.Load() && sameQueue {
			return
		}
		yield(a2a.NewStatusUpdateEvent(execCtx, a2a.TaskStateCanceled, nil), nil)
	}
}

// Cleanup releases resources associated with a completed request. When a canceled request ends an input-required
// or auth-required task, Cleanup cancels the remote agent tasks behind its pending calls, as [HandleInputRequired]
// defines them.
func (e *Executor) Cleanup(ctx context.Context, execCtx *a2asrv.ExecutorContext, result a2a.SendMessageResult, cause error) {
	cfg, err := e.createRunnerConfig(ctx, execCtx)
	if err != nil {
		log.Error(ctx, "failed to create runner config", err)

		if e.config.A2AExecutionCleanupCallback != nil {
			e.config.A2AExecutionCleanupCallback(ctx, execCtx, []*a2a.AgentCard{}, result, cause)
		}
		return
	}

	remoteSubagents := findRemoteSubagents(cfg.Agent)

	// If the task was waiting for input or for a credential and got successfully canceled, cancel the remote
	// sub-agent tasks behind its pending calls.
	if execCtx.StoredTask != nil && isPausedState(execCtx.StoredTask.Status.State) {
		if task, ok := result.(*a2a.Task); ok && task.Status.State == a2a.TaskStateCanceled && execCtx.Message == nil {
			if err := e.cancelChildInputRequiredTasks(ctx, execCtx, execCtx.StoredTask.Status, cfg, remoteSubagents); err != nil {
				log.Warn(ctx, "failed to cancel subagent tasks waiting for input", "cause", err)
			}
		}
	}

	if e.config.A2AExecutionCleanupCallback != nil {
		subAgentCards := make([]*a2a.AgentCard, len(remoteSubagents))
		for i, subagent := range remoteSubagents {
			subAgentCards[i] = subagent.config.AgentCard
		}
		e.config.A2AExecutionCleanupCallback(ctx, execCtx, subAgentCards, result, cause)
	} else if cause != nil {
		if execCtx.Message != nil {
			log.Warn(ctx, "execution failed", "error", cause)
		} else {
			log.Warn(ctx, "cancellation failed", "error", cause)
		}
	}
}

// isPausedState reports whether a task in state waits for the client to answer its pending function calls.
func isPausedState(state a2a.TaskState) bool {
	return state == a2a.TaskStateInputRequired || state == a2a.TaskStateAuthRequired
}

func (e *Executor) cancelChildInputRequiredTasks(ctx context.Context, reqCtx *a2asrv.ExecutorContext, status a2a.TaskStatus, cfg RunnerConfig, subagents []remoteAgent) error {
	if len(subagents) == 0 {
		return nil
	}

	meta := toInvocationMeta(ctx, cfg, reqCtx)
	getSessionResponse, err := cfg.SessionService.Get(ctx, &session.GetRequest{
		AppName:   cfg.AppName,
		UserID:    meta.userID,
		SessionID: meta.sessionID,
	})
	if err != nil {
		return fmt.Errorf("failed to get a session: %w", err)
	}

	tasksToCancel, err := getSubagentTasksToCancel(ctx, status, getSessionResponse.Session)
	if err != nil {
		return fmt.Errorf("subtask search failed: %w", err)
	}
	if len(tasksToCancel) == 0 {
		return nil
	}

	var failures []error
	clientCache := map[string]iremoteagent.A2AClient{}
	for _, task := range tasksToCancel { // TODO(yarolegovich): run in parallel (how to limit?)
		remoteSubagentIdx := slices.IndexFunc(subagents, func(a remoteAgent) bool { return a.agent.Name() == task.agentName })
		if remoteSubagentIdx < 0 {
			continue
		}
		remoteSubagent := subagents[remoteSubagentIdx]
		// The subagent's client may carry the auth transport remoteagent.NewA2A
		// installs for A2AConfig.Auth, which keys the credential on the scope.
		// Without it the provider would see no identity for this cancel, and a
		// secured remote would leave its task running. The client provider and
		// a card fetch see it too, matching the remote agent's own run loop.
		id := iremoteagent.CallIdentity{AppName: cfg.AppName, UserID: meta.userID, SessionID: meta.sessionID, AgentName: task.agentName}
		scopedCtx := iremoteagent.AttachAuthScope(ctx, remoteSubagent.config, id)
		client, ok := clientCache[task.agentName]
		if !ok {
			_, newClient, err := iremoteagent.CreateA2AClient(scopedCtx, remoteSubagent.config)
			if err != nil {
				failures = append(failures, fmt.Errorf("failed to create A2A client: %w", err))
				continue
			}
			clientCache[task.agentName] = newClient
			client = newClient
		}
		_, err = client.CancelTask(scopedCtx, &a2a.CancelTaskRequest{ID: task.taskID})
		if err != nil {
			failures = append(failures, fmt.Errorf("failed to cancel task: %w", err))
			continue
		}
	}
	for _, client := range clientCache {
		if err := client.Destroy(); err != nil {
			failures = append(failures, fmt.Errorf("client destroy failed: %w", err))
		}
	}
	return errors.Join(failures...)
}

// process runs the agent and publishes its events. Processing failures are delivered as Task failed events. yield
// adds [ADKExtensionURI] to what it publishes and raw adds nothing; raw publishes what the interceptor hooks return.
func (e *Executor) process(ctx InterceptorContext, r Runner, runConfig agent.RunConfig, processor *eventProcessor, activeRun *activeTaskRun, yield, raw func(a2a.Event, error) bool) {
	meta := processor.meta
	runErr, stopped := consumeRunnerWithAbort(ctx, r, meta.userID, meta.sessionID, ctx.UserContent(), runConfig, activeRun, func(adkEvent *session.Event) bool {
		events, pErr := processor.processAll(ctx, adkEvent)
		if pErr == nil {
			var invocationMeta map[string]any
			if processor.converter != nil {
				invocationMeta = meta.eventMeta
			}
			pErr = e.publish(ctx, processor, adkEvent, events, invocationMeta, raw)
			if errors.Is(pErr, errStopped) {
				return false
			}
		}
		if pErr != nil {
			if isCancellation(ctx, pErr) {
				yield(nil, pErr)
				return false
			}
			cause := pErr
			if !errors.As(pErr, new(verbatimError)) {
				cause = fmt.Errorf("processor failed: %w", pErr)
			}
			event := processor.makeTaskFailedEvent(ctx, cause, adkEvent)
			e.writeFinalTaskStatus(ctx, yield, processor.makeFinalArtifactUpdate(), event, pErr)
			return false
		}
		return true
	})
	if stopped {
		return
	}
	if runErr != nil {
		if isCancellation(ctx, runErr) {
			yield(nil, runErr)
			return
		}
		event := processor.makeTaskFailedEvent(ctx, fmt.Errorf("agent run failed: %w", runErr), nil)
		e.writeFinalTaskStatus(ctx, yield, processor.makeFinalArtifactUpdate(), event, runErr)
		return
	}

	if activeRun.isAborted() {
		processor.aborted = true
	}
	finalStatus := processor.makeFinalStatusUpdate()
	if err := processor.finalError(); err != nil {
		e.writeFinalTaskStatus(ctx, yield, processor.makeFinalArtifactUpdate(), processor.makeTaskFailedEvent(ctx, err, nil), err)
		return
	}
	finalCause := processor.unresolvedFailureCause()
	sink := yield
	if hasAfterAgent(e.config.ExecuteInterceptors) {
		// The hooks get the key, and what they return is published as it is.
		addADKExtensionMeta(finalStatus)
		hooked, err := runAfterAgent(ctx, e.config.ExecuteInterceptors, finalStatus)
		if err != nil {
			if isCancellation(ctx, err) {
				yield(nil, err)
				return
			}
			e.writeFinalTaskStatus(ctx, yield, processor.makeFinalArtifactUpdate(), processor.makeTaskFailedEvent(ctx, err, nil), err)
			return
		}
		finalStatus, sink = hooked, raw
	}
	if e.writeFinalTaskStatus(ctx, sink, processor.makeFinalArtifactUpdate(), finalStatus, finalCause) && finalStatus.Status.State == a2a.TaskStateCanceled {
		activeRun.markTerminalCancelEmitted()
	}
}

// errStopped reports that the consumer of Execute stopped reading.
var errStopped = errors.New("event consumer stopped")

// publish yields, through raw, the events of one ADK event. For each event it merges a non-empty invocationMeta
// into the metadata, its keys winning, adds [ADKExtensionURI] to a status or artifact update, runs
// [ExecutorConfig.AfterEventCallback] on an artifact update, then yields what the AfterEvent hooks return for it,
// recording the ids of published artifact updates when the processor records them. The executor passes
// invocationMeta for the events of an [ADKEventConverter]; the default conversion writes the invocation keys
// itself. It returns the callback's or the chain's error, or errStopped when raw returns false.
func (e *Executor) publish(ctx InterceptorContext, processor *eventProcessor, adkEvent *session.Event, events []a2a.Event, invocationMeta map[string]any, raw func(a2a.Event, error) bool) error {
	for _, event := range events {
		if len(invocationMeta) > 0 {
			setMeta(event, mergeMeta(event.Meta(), invocationMeta))
		}
		addADKExtensionMeta(event)
		if artifact, ok := event.(*a2a.TaskArtifactUpdateEvent); ok && e.config.AfterEventCallback != nil {
			if err := e.config.AfterEventCallback(ctx, adkEvent, artifact); err != nil {
				return err
			}
		}
		chain, err := runAfterEvent(ctx, e.config.ExecuteInterceptors, event, processor.current)
		if err != nil {
			return err
		}
		for _, published := range chain {
			if artifact, ok := published.(*a2a.TaskArtifactUpdateEvent); ok && artifact.Artifact != nil && processor.publishedArtifacts != nil {
				processor.publishedArtifacts[artifact.Artifact.ID] = true
			}
			if !raw(published, nil) {
				return errStopped
			}
		}
	}
	return nil
}

// setMeta replaces the metadata of a status or artifact update, the only kinds [validateConverterEvents] lets
// through and the default conversion makes.
func setMeta(event a2a.Event, meta map[string]any) {
	switch v := event.(type) {
	case *a2a.TaskStatusUpdateEvent:
		v.Metadata = meta
	case *a2a.TaskArtifactUpdateEvent:
		v.Metadata = meta
	}
}

func (e *Executor) writeFinalTaskStatus(
	ctx ExecutorContext,
	yield func(a2a.Event, error) bool,
	partialReset *a2a.TaskArtifactUpdateEvent,
	status *a2a.TaskStatusUpdateEvent,
	err error,
) bool {
	if e.config.AfterExecuteCallback != nil {
		if err = e.config.AfterExecuteCallback(ctx, status, err); err != nil {
			yield(nil, fmt.Errorf("after execute: %w", err))
			return false
		}
	}
	if partialReset != nil {
		// Only the new stream makes a partial-artifact reset. With an AfterAgent hook yield is the raw sink, which
		// adds no ADKExtensionURI, so the key is added here.
		addADKExtensionMeta(partialReset)
		if !yield(partialReset, nil) {
			return false
		}
	}
	return yield(status, nil)
}

// resolveSession returns the id of the session of userID and sessionID, creating the session with an empty state
// when it is missing. An empty sessionID always creates a session, with an id the session service generates.
func (e *Executor) resolveSession(ctx context.Context, cfg RunnerConfig, userID, sessionID string) (string, error) {
	service := cfg.SessionService

	if sessionID != "" {
		got, err := service.Get(ctx, &session.GetRequest{
			AppName:   cfg.AppName,
			UserID:    userID,
			SessionID: sessionID,
		})
		if err == nil {
			return got.Session.ID(), nil
		}
	}

	created, err := service.Create(ctx, &session.CreateRequest{
		AppName:   cfg.AppName,
		UserID:    userID,
		SessionID: sessionID,
		State:     make(map[string]any),
	})
	if err != nil {
		return "", fmt.Errorf("failed to create a session: %w", err)
	}
	return created.Session.ID(), nil
}

func (e *Executor) createRunnerConfig(ctx context.Context, reqCtx *a2asrv.ExecutorContext) (RunnerConfig, error) {
	executorPlugin, err := newExecutorPlugin()
	if err != nil {
		return RunnerConfig{}, fmt.Errorf("failed to create a2a-plugin: %w", err)
	}
	cfg, _, err := e.config.RunnerProvider(ctx, reqCtx, executorPlugin.plugin)
	if err != nil {
		return RunnerConfig{}, fmt.Errorf("runner provider failed: %w", err)
	}
	return cfg, nil
}

func newDefaultRunnerProvider(baseConfig runner.Config) RunnerProvider {
	return func(ctx context.Context, reqCtx *a2asrv.ExecutorContext, plugin *plugin.Plugin) (RunnerConfig, Runner, error) {
		if baseConfig.Agent == nil {
			return RunnerConfig{}, nil, fmt.Errorf("runner.Config.Agent is not provided")
		}
		if baseConfig.SessionService == nil {
			return RunnerConfig{}, nil, fmt.Errorf("runner.Config.SessionService is not provided")
		}

		cfg := baseConfig
		cfg.PluginConfig.Plugins = append(slices.Clone(cfg.PluginConfig.Plugins), plugin)
		r, err := runner.New(cfg)
		if err != nil {
			return RunnerConfig{}, nil, err
		}
		return toInternalRunnerConfig(cfg), &defaultRunner{runner: r}, nil
	}
}

type defaultRunner struct {
	runner *runner.Runner
}

func (r *defaultRunner) Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig) iter.Seq2[*session.Event, error] {
	return r.runner.Run(ctx, userID, sessionID, msg, cfg)
}

func toInternalRunnerConfig(cfg runner.Config) RunnerConfig {
	return RunnerConfig{
		Agent:           cfg.Agent,
		AppName:         cfg.AppName,
		SessionService:  cfg.SessionService,
		ArtifactService: cfg.ArtifactService,
	}
}
