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

package agent

import "google.golang.org/adk/v2/session"

// holds Agent internal state
type Agent interface {
	internal() *State
}

type State struct {
	AgentType Type
	Config    any

	// OnBeforeAgentCallbackEvent, if set, is called with the event produced by
	// the before-agent callbacks, before it is yielded. It lets an agent type
	// give a short-circuit response the same handling as one from its own run.
	OnBeforeAgentCallbackEvent func(*session.Event)

	// DescriptionFallback, if set, is consulted by Description() when the
	// configured description is empty. It is set before the agent is returned
	// from its constructor and must be safe for concurrent use.
	DescriptionFallback func() string
}

type Type string

const (
	TypeLLMAgent        Type = "LLMAgent"
	TypeLoopAgent       Type = "LoopAgent"
	TypeSequentialAgent Type = "SequentialAgent"
	TypeParallelAgent   Type = "ParallelAgent"
	TypeWorkflowAgent   Type = "WorkflowAgent"
	TypeCustomAgent     Type = "CustomAgent"
	TypeRemoteAgent     Type = "RemoteAgent"
)

func (s *State) internal() *State { return s }

func Reveal(a Agent) *State { return a.internal() }
