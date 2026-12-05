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

	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/session"
)

// ExecutorContext provides read-only information about the context of an A2A agent execution.
// An execution starts with a user message and ends with a task in a terminal or input-required state.
type ExecutorContext interface {
	context.Context

	// SessionID is ID of the session. It is passed as contextID in A2A request.
	SessionID() string
	// UserID is ID of the user who made the request. It is the name of the authenticated user on the
	// [a2asrv.CallContext], or "A2A_USER_" followed by the context ID when the caller is not authenticated,
	// even if the unauthenticated user carries a name.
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

type executorContext struct {
	context.Context
	meta        invocationMeta
	plugin      *executorPlugin
	userContent *genai.Content
}

func newExecutorContext(ctx context.Context, meta invocationMeta, plugin *executorPlugin, userContent *genai.Content) ExecutorContext {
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
