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

// Package sequentialagent provides an agent that runs its sub-agents in a sequence.
package sequentialagent

import (
	"errors"
	"fmt"
	"io"
	"iter"
	"log"
	"sync"
	"sync/atomic"

	"google.golang.org/adk/v2/agent"
	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/agent/parentmap"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/functiontool"
)

// seqAgent is the agent returned by New; it augments the base agent with the
// live-mode entry point.
type seqAgent struct {
	agent.Agent
	*agentinternal.State
	impl *sequentialAgent
}

func (s *seqAgent) RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
	if ctx == nil {
		return nil, nil, errors.New("invocation context must not be nil")
	}
	var ag agent.Agent = s
	if ctx.Agent() != ag {
		ctx = ctx.WithICDelta(&agent.InvocationContextDelta{Agent: &ag})
	}
	if parentmap.FromContext(ctx) == nil && len(s.SubAgents()) > 0 {
		if pm, err := parentmap.New(s); err == nil {
			newCtx := parentmap.ToContext(ctx, pm)
			ctx = ctx.WithICDelta(&agent.InvocationContextDelta{Context: &newCtx})
		}
	}
	return s.impl.RunLive(ctx)
}

// FindAgent returns the agent with the given name in s and its descendants.
// For s's own name it returns s, not the embedded base agent.
func (s *seqAgent) FindAgent(name string) agent.Agent {
	if s.Name() == name {
		return s
	}
	return s.FindSubAgent(name)
}

// New creates a SequentialAgent.
//
// SequentialAgent executes its sub-agents once, in the order they are listed.
// Use the SequentialAgent when you want the execution to occur in a fixed,
// strict order.
func New(cfg Config) (agent.Agent, error) {
	if cfg.AgentConfig.Run != nil {
		return nil, fmt.Errorf("SequentialAgent doesn't allow custom Run implementations")
	}
	if cfg.AgentConfig.RunLive != nil {
		return nil, fmt.Errorf("SequentialAgent doesn't allow custom RunLive implementations")
	}

	sequentialAgentImpl := &sequentialAgent{}
	cfg.AgentConfig.Run = sequentialAgentImpl.Run

	sequentialAgent, err := agent.New(cfg.AgentConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to create base agent: %w", err)
	}

	internalAgent, ok := sequentialAgent.(agentinternal.Agent)
	if !ok {
		return nil, fmt.Errorf("internal error: failed to convert to internal agent")
	}
	state := agentinternal.Reveal(internalAgent)
	state.AgentType = agentinternal.TypeSequentialAgent
	state.Config = cfg

	return &seqAgent{Agent: sequentialAgent, State: state, impl: sequentialAgentImpl}, nil
}

// Config defines the configuration for a SequentialAgent.
type Config struct {
	// Basic agent setup.
	AgentConfig agent.Config
}

type sequentialAgent struct{}

func (a *sequentialAgent) Run(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		subAgents := ctx.Agent().SubAgents()
		if indexes := utils.GraphResumeIndexes(ctx); len(indexes) > 0 {
			subAgents = subAgents[indexes[0]:]
		}
		for _, subAgent := range subAgents {
			for event, err := range subAgent.Run(utils.PassErrRelay(ctx, subAgent)) {
				// A failed sub-agent ends the sequence, as in adk-python: later
				// sub-agents would run without the output they depend on.
				if !yield(event, err) || err != nil {
					return
				}
			}
		}
	}
}

type sequentialLiveSession struct {
	mu            sync.Mutex
	activeSess    agent.LiveSession
	liveQueue     *agent.LiveRequestQueue
	closed        bool
	consumedClose atomic.Bool
}

func (s *sequentialLiveSession) ConsumedQueueClose() bool {
	return s.consumedClose.Load()
}

func (s *sequentialLiveSession) Send(req agent.LiveRequest) error {
	_, err := s.SendAndRecord(req)
	return err
}

func (s *sequentialLiveSession) SendAndRecord(req agent.LiveRequest) (bool, error) {
	s.mu.Lock()
	closed, activeSess, liveQueue := s.closed, s.activeSess, s.liveQueue
	s.mu.Unlock()
	if closed {
		return false, io.EOF
	}
	if err := utils.PrepareLiveRequest(&req); err != nil {
		return false, err
	}
	if liveQueue != nil {
		liveQueue.Send(req)
		return false, nil
	}
	if activeSess == nil {
		return false, fmt.Errorf("no active sub-agent live session")
	}
	if sr, ok := activeSess.(interface {
		SendAndRecord(agent.LiveRequest) (bool, error)
	}); ok {
		return sr.SendAndRecord(req)
	}
	return false, activeSess.Send(req)
}

func (s *sequentialLiveSession) Close() error {
	s.mu.Lock()
	s.closed = true
	activeSess := s.activeSess
	s.mu.Unlock()
	if activeSess != nil {
		return activeSess.Close()
	}
	return nil
}

func (s *sequentialLiveSession) markEnded() {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
}

func (s *sequentialLiveSession) isClosed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

func (s *sequentialLiveSession) setActiveSession(sess agent.LiveSession) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return false
	}
	s.activeSess = sess
	return true
}

func (a *sequentialAgent) RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
	subAgents := ctx.Agent().SubAgents()
	if len(subAgents) == 0 {
		return nil, nil, fmt.Errorf("sequential agent has no sub-agents")
	}

	// Inject task_completed tool into sub LLM agents
	type taskCompletedArgs struct{}
	type taskCompletedResults struct {
		Result string `json:"result"`
	}

	taskCompletedTool, err := functiontool.New(functiontool.Config{
		Name:        "task_completed",
		Description: "Signals that the agent has successfully completed the user's question or task.",
	}, func(ctx agent.Context, args taskCompletedArgs) (taskCompletedResults, error) {
		return taskCompletedResults{Result: "Task completion signaled."}, nil
	})
	if err != nil {
		return nil, nil, fmt.Errorf("failed to create task_completed tool: %w", err)
	}

	visited := make(map[agent.Agent]bool)
	var injectSubAgents func(agents []agent.Agent)
	injectSubAgents = func(agents []agent.Agent) {
		for _, child := range agents {
			if llmAgent, ok := child.(llminternal.Agent); ok && llminternal.Reveal(llmAgent).OutputArtifact != "" {
				continue
			}
			if visited[child] {
				continue
			}
			visited[child] = true
			if llmAgent, ok := child.(llminternal.Agent); ok {
				state := llminternal.Reveal(llmAgent)
				// Live callers must observe the completed injection before using
				// the shared tool slice and instruction.
				state.LiveModeInjection.Do(func() {
					for _, t := range state.Tools {
						if t.Name() == "task_completed" {
							return
						}
					}
					state.Tools = append(state.Tools, taskCompletedTool)
					instructionSuffix := "\nIf you finished the user's request according to its description, call the task_completed function to exit so the next agents can take over. When calling this function, do not generate any text other than the function call."
					// InstructionProvider takes over Instruction when both are set,
					// so the suffix goes on whichever one the agent's requests use.
					if provider := state.InstructionProvider; provider != nil {
						state.InstructionProvider = func(ctx agent.ReadonlyContext) (string, error) {
							instruction, err := provider(ctx)
							if err != nil {
								return instruction, err
							}
							return instruction + instructionSuffix, nil
						}
					} else {
						state.Instruction += instructionSuffix
					}
				})
			} else if _, live := child.(agent.LiveAgent); live && len(child.SubAgents()) > 0 {
				injectSubAgents(child.SubAgents())
			}
		}
	}
	injectSubAgents(subAgents)

	var liveQueue *agent.LiveRequestQueue
	rc := runconfig.FromContext(ctx)
	if rc == nil || !rc.RunnerQueueLocked {
		if qCtx := agent.LiveRequestQueueFromContext(ctx); qCtx != nil {
			liveQueue = qCtx
			if rc == nil || rc.LiveRequestQueue != qCtx {
				internalRC := rc.WithLiveRequestQueue(qCtx)
				newCtx := runconfig.ToContext(ctx, internalRC)
				ctx = ctx.WithICDelta(&agent.InvocationContextDelta{Context: &newCtx})
			}
		} else if rc != nil && rc.LiveRequestQueue != nil {
			internalRC := rc.WithLiveRequestQueue(nil)
			newCtx := runconfig.ToContext(ctx, internalRC)
			ctx = ctx.WithICDelta(&agent.InvocationContextDelta{Context: &newCtx})
		}
	} else {
		liveQueue = rc.LiveRequestQueue
	}
	seqSess := &sequentialLiveSession{liveQueue: liveQueue}

	type queueCloseConsumer interface {
		ConsumedQueueClose() bool
	}
	recordConsumedClose := func(subSess agent.LiveSession) {
		if c, ok := subSess.(queueCloseConsumer); ok && c.ConsumedQueueClose() {
			seqSess.consumedClose.Store(true)
		}
	}

	wrappedIter := func(yield func(*session.Event, error) bool) {
		defer seqSess.markEnded()
		for _, child := range subAgents {
			if seqSess.isClosed() || seqSess.ConsumedQueueClose() {
				return
			}
			if _, ok := child.(agent.LiveAgent); !ok {
				if !yield(nil, fmt.Errorf("sub-agent %s does not support Live Run", child.Name())) {
					return
				}
				return
			}

			subCtx := ctx.WithICDelta(&agent.InvocationContextDelta{Agent: &child})
			subSess, innerIter, err := agent.RunLive(subCtx, child)
			if err != nil {
				if !yield(nil, fmt.Errorf("sub-agent %s RunLive failed: %w", child.Name(), err)) {
					return
				}
				return
			}

			if seqSess.setActiveSession(subSess) {
				for ev, err := range innerIter {
					// A failed sub-agent ends the sequence, as in Run.
					if !yield(ev, err) || err != nil {
						if err := subSess.Close(); err != nil {
							log.Printf("error closing sub-session: %v\n", err) //nolint:forbidigo // pre-slog call site
						}
						recordConsumedClose(subSess)
						return
					}
				}
			}
			if err := subSess.Close(); err != nil {
				log.Printf("error closing sub-session: %v\n", err) //nolint:forbidigo // pre-slog call site
			}
			recordConsumedClose(subSess)
		}
	}

	return seqSess, wrappedIter, nil
}
