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
	"iter"
	"sync"

	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/session"
)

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
	RequestContext() *a2asrv.ExecutorContext
}

// InterceptorContext is the [ExecutorContext] of one execution, with the app name and artifact service. The executor
// passes it to the [ExecuteInterceptor.AfterEvent] and [ExecuteInterceptor.AfterAgent] hooks.
//
// The executor builds one InterceptorContext per execution, after the session is resolved, and passes the same value
// to every hook call of that execution: SessionID returns the resolved session ID, which differs from the request
// converter's when the session service generated one, UserID the request converter's user ID, and RequestContext the
// request the [ExecuteInterceptor.BeforeAgent] hooks returned. Only the executor implements InterceptorContext, so a
// later version may add methods to it. A hook must not keep it after the hook returns. Its methods are safe for
// concurrent use.
type InterceptorContext interface {
	ExecutorContext

	// AppName returns the AppName of the [RunnerConfig] the runner provider returned for this execution. It is
	// empty only when the provider returned an empty one.
	AppName() string

	// ArtifactService returns the artifact service of the [RunnerConfig] the runner provider returned for this
	// execution, or nil when none was configured.
	ArtifactService() artifact.Service

	markArtifactsProcessed(event *session.Event) bool
}

type executorContext struct {
	context.Context
	meta        invocationMeta
	plugin      *executorPlugin
	userContent *genai.Content

	artifactsMu             sync.Mutex
	processedArtifactEvents map[*session.Event]struct{}
}

func newExecutorContext(ctx context.Context, meta invocationMeta, plugin *executorPlugin, userContent *genai.Content) InterceptorContext {
	return &executorContext{
		Context:     ctx,
		meta:        meta,
		plugin:      plugin,
		userContent: userContent,
	}
}

func (ec *executorContext) SessionID() string {
	return ec.meta.sessionID
}

func (ec *executorContext) UserID() string {
	return ec.meta.userID
}

func (ec *executorContext) AppName() string {
	return ec.meta.appName
}

func (ec *executorContext) ArtifactService() artifact.Service {
	return ec.meta.artifactService
}

func (ec *executorContext) markArtifactsProcessed(event *session.Event) bool {
	ec.artifactsMu.Lock()
	defer ec.artifactsMu.Unlock()
	if ec.processedArtifactEvents == nil {
		ec.processedArtifactEvents = make(map[*session.Event]struct{})
	}
	if _, seen := ec.processedArtifactEvents[event]; seen {
		return false
	}
	ec.processedArtifactEvents[event] = struct{}{}
	return true
}

func (ec *executorContext) AgentName() string {
	return ec.meta.agentName
}

func (ec *executorContext) ReadonlyState() session.ReadonlyState {
	session := ec.plugin.invocationSession
	if session == nil {
		return emptySessionState{}
	}
	return session.State()
}

func (ec *executorContext) Events() session.Events {
	session := ec.plugin.invocationSession
	if session == nil {
		return emptySessionEvents{}
	}
	return session.Events()
}

func (ec *executorContext) RequestContext() *a2asrv.ExecutorContext {
	return ec.meta.reqCtx
}

func (ec *executorContext) UserContent() *genai.Content {
	return ec.userContent
}

type emptySessionState struct{}

func (emptySessionState) Get(string) (any, error) {
	return nil, session.ErrStateKeyNotExist
}

func (emptySessionState) All() iter.Seq2[string, any] {
	return func(yield func(string, any) bool) {}
}

type emptySessionEvents struct{}

func (emptySessionEvents) At(i int) *session.Event {
	return nil
}

func (emptySessionEvents) All() iter.Seq[*session.Event] {
	return func(yield func(*session.Event) bool) {}
}

func (emptySessionEvents) Len() int {
	return 0
}
