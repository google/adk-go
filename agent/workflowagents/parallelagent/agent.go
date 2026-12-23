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

// Package parallelagent provides an agent that runs its sub-agents in parallel.
//
// Deprecated: Use [google.golang.org/adk/v2/agent/workflowagent.New] with
// fan-out [google.golang.org/adk/v2/workflow] edges instead (for example, wrap
// each agent with [google.golang.org/adk/v2/workflow.NewAgentNode], fan out
// from [google.golang.org/adk/v2/workflow.Start] with
// [google.golang.org/adk/v2/workflow.EdgeBuilder.AddFanOut], and optionally
// join results with [google.golang.org/adk/v2/workflow.NewJoinNode] and
// [google.golang.org/adk/v2/workflow.EdgeBuilder.AddFanIn]).
package parallelagent

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"runtime/debug"
	"sync/atomic"

	"go.opentelemetry.io/otel/trace"
	"golang.org/x/sync/errgroup"

	"google.golang.org/adk/v2/agent"
	agentinternal "google.golang.org/adk/v2/internal/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
)

// Config defines the configuration for a ParallelAgent.
//
// Deprecated: Use [google.golang.org/adk/v2/agent/workflowagent.Config] instead.
type Config struct {
	// Basic agent setup.
	AgentConfig agent.Config
}

// New creates a ParallelAgent.
//
// Parallel agent runs its sub-agents in parallel in isolated manner.
//
// This approach is beneficial for scenarios requiring multiple perspectives or
// attempts on a single task, such as:
// - Running different algorithms simultaneously.
// - Generating multiple responses for review by a subsequent evaluation agent.
//
// If a direct sub-agent yields an event with Actions.Escalate, the agent yields
// that event, cancels the remaining branches and ends. If an error that counts
// (see below) has already been recorded by then, the agent yields the first
// such error instead of the event. If no direct sub-agent escalates and a
// branch fails, the agent yields the error errgroup keeps, which is the first
// one a branch returned. That can differ from the first one to count, because a
// branch returns its error only after its sub-agent has finished cleaning up.
//
// An error counts once a direct sub-agent yields it, including an error a
// SequentialAgent or LoopAgent sub-agent passes up from its own sub-agents. An
// error from inside a nested ParallelAgent counts as soon as it counts for that
// agent, even while the agents in between are still cleaning up, but only if
// every agent it runs through on the way up is one returned by
// parallelagent.New, sequentialagent.New or loopagent.New. This follows the
// agents as they run, not as they are declared in SubAgents. Any other agent,
// such as a workflow agent, a custom agent or a type that embeds one of these,
// can catch or retry the error, so an error from a ParallelAgent it runs counts
// only once that agent yields it. Once a nested ParallelAgent has ended on its
// own escalation, no error from the branches it cancels, or from any agent
// inside them, counts. Neither does the context error a branch ends with when
// it is canceled while handing over an event. Escalations from deeper agents
// are passed through and do not stop this agent.
//
// A panic in a sub-agent's Run fails its branch with an error, which counts
// once the branch has recovered the panic. The error does not carry the panic
// value.
//
// Deprecated: Use [google.golang.org/adk/v2/agent/workflowagent.New] with
// fan-out [google.golang.org/adk/v2/workflow] edges and
// [google.golang.org/adk/v2/workflow.JoinNode] instead.
func New(cfg Config) (agent.Agent, error) {
	if cfg.AgentConfig.Run != nil {
		return nil, fmt.Errorf("ParallelAgent doesn't allow custom Run implementations")
	}

	cfg.AgentConfig.Run = run

	parallelAgent, err := agent.New(cfg.AgentConfig)
	if err != nil {
		return nil, err
	}

	internalAgent, ok := parallelAgent.(agentinternal.Agent)
	if !ok {
		return nil, fmt.Errorf("internal error: failed to convert to internal agent")
	}
	state := agentinternal.Reveal(internalAgent)
	state.AgentType = agentinternal.TypeParallelAgent
	state.Config = cfg

	return parallelAgent, nil
}

func run(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	curAgent := ctx.Agent()

	// Cancelable so an early consumer stop aborts each sub-agent's in-flight Run
	// promptly. Teardown still runs to completion and the iterator waits for it
	// (see the deferred cleanup), so a sub-agent that blocks in teardown blocks run.
	subAgentsCtx, cancelSubAgents := context.WithCancel(ctx)

	var (
		errGroup, errGroupCtx = errgroup.WithContext(subAgentsCtx)
		doneChan              = make(chan bool)
		resultsChan           = make(chan result)
		// The first error to count: one a sub-agent yielded, one a
		// ParallelAgent below reported through the relay, or one for a
		// recovered panic. The first two are recorded before that
		// sub-agent's Run unwinds, the last one after. The escalation path
		// seals it with errSealed, so errors from the branches it cancels are
		// neither recorded nor reported.
		firstErr atomic.Pointer[error]
	)

	subAgents := ctx.Agent().SubAgents()
	if indexes := utils.GraphResumeIndexes(ctx); len(indexes) > 0 {
		selected := make([]agent.Agent, 0, len(indexes))
		for _, i := range indexes {
			selected = append(selected, subAgents[i])
		}
		subAgents = selected
	}
	subAgentNames := make(map[string]bool, len(subAgents))
	for _, subAgent := range subAgents {
		subAgentNames[subAgent.Name()] = true
		branch := fmt.Sprintf("%s.%s", curAgent.Name(), subAgent.Name())
		if ctx.Branch() != "" {
			branch = fmt.Sprintf("%s.%s", ctx.Branch(), branch)
		}
		errGroup.Go(func() (err error) {
			wrap := func(err error) error {
				return fmt.Errorf("failed to run sub-agent %q: %w", subAgent.Name(), err)
			}
			onErr := func(err error) {
				err = wrap(err)
				// Once an error is recorded, this agent yields an error unless
				// its caller stops reading first: this one in place of an
				// escalation, or otherwise the one
				// errGroup.Wait returns, which is the first a branch returns and
				// may be a different one. An enclosing ParallelAgent would get
				// an error only after that Wait, so report this one there now.
				if firstErr.CompareAndSwap(nil, &err) {
					utils.ReportErr(ctx, err)
				}
			}
			// A panic that reaches this goroutine would end the process, so
			// the branch fails with an error instead. The panic value can
			// carry anything the sub-agent held, and the run error can reach
			// REST clients and models: the error is a generic one, and the
			// value and the stack go to telemetry.RecordPanic, which records
			// them on the span only when content capture allows it.
			defer func() {
				if r := recover(); r != nil {
					panicErr := errors.New("panicked")
					telemetry.RecordPanic(trace.SpanFromContext(ctx), wrap(fmt.Errorf("panicked: %v\nstack: %s", r, debug.Stack())))
					onErr(panicErr)
					err = wrap(panicErr)
				}
			}()
			// A ParallelAgent below subAgent reports its error here as soon as
			// it records it, if every agent in between passed the relay on.
			relayCtx := utils.WithErrRelay(errGroupCtx, ctx.InvocationID(), subAgent, onErr)
			// Keep the parent's isolation scope: a workflow node stamps it on
			// every event the branches emit, and the LLM history filter matches
			// it exactly, so an unscoped branch would lose its own turns.
			subCtx := icontext.NewInvocationContext(relayCtx, icontext.InvocationContextParams{
				Artifacts:      ctx.Artifacts(),
				Memory:         ctx.Memory(),
				Session:        ctx.Session(),
				Branch:         branch,
				IsolationScope: ctx.IsolationScope(),
				Agent:          subAgent,
				UserContent:    ctx.UserContent(),
				RunConfig:      ctx.RunConfig(),
				InvocationID:   ctx.InvocationID(),
			})

			if err := runSubAgent(subCtx, subAgent, resultsChan, doneChan, onErr); err != nil {
				return wrap(err)
			}

			return nil
		})
	}

	go func() {
		if err := errGroup.Wait(); err != nil {
			select {
			case resultsChan <- result{err: err}:
			case <-doneChan:
			}
		}
		close(resultsChan)
	}()

	return func(yield func(*session.Event, error) bool) {
		// Await sub-agent goroutines (incl. their deferred teardown) before
		// returning, even on early stop: cancel them, then drain resultsChan, which
		// the funnel closes only after errGroup.Wait(). Otherwise teardown can
		// outlive the run and touch an already-ended context.
		defer func() {
			cancelSubAgents()
			close(doneChan)
			for range resultsChan { // drain until the funnel closes resultsChan
			}
		}()

		for res := range resultsChan {
			// An escalation from a direct sub-agent ends this agent, as in
			// adk-python (_asks_this_agent_to_exit). Escalations from deeper agents
			// are passed through and do not end this one. The deferred cleanup
			// cancels the remaining branches.
			if res.event != nil && res.event.Actions.Escalate && subAgentNames[res.event.Author] {
				// An error a sub-agent yielded before this point must still reach
				// the caller, even if that sub-agent is still unwinding or the
				// caller has canceled since. Sealing the record keeps errors from
				// the branches canceled below out of it.
				if !firstErr.CompareAndSwap(nil, &errSealed) {
					yield(nil, *firstErr.Load())
					return
				}
				yield(res.event, nil)
				return
			}

			shouldContinue := yield(res.event, res.err)

			// Signal sub-agent that event processing (including session append) is complete
			if res.ackChan != nil {
				close(res.ackChan)
			}

			if !shouldContinue {
				break
			}
		}
	}
}

// runSubAgent forwards the events of agent to results. onErr is called with an
// error the agent yields before runSubAgent returns it, since returning waits
// for the agent's Run to unwind. The context error returned when ctx ends
// during a handover is not passed to onErr.
func runSubAgent(ctx agent.InvocationContext, agent agent.Agent, results chan<- result, done <-chan bool, onErr func(error)) error {
	for event, err := range agent.Run(ctx) {
		if err != nil {
			onErr(err)
			return err
		}

		ackChan := make(chan struct{})

		select {
		case <-done:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		case results <- result{
			event:   event,
			ackChan: ackChan,
		}:
			// Wait for runner to finish processing before continuing to next iteration
			select {
			case <-ackChan:
			case <-done:
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		}
	}
	return nil
}

// errSealed marks the error record of a ParallelAgent that has ended on an
// escalation.
var errSealed = errors.New("parallel agent ended on an escalation")

type result struct {
	event   *session.Event
	err     error
	ackChan chan struct{}
}
