// Copyright 2026 Google LLC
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

package workflow

import (
	"errors"
	"time"

	"google.golang.org/adk/v2/agent"
)

// defaultRetryConfig is the default retry configuration for a node.
var defaultRetryConfig = RetryConfig{
	MaxAttempts:   5,
	InitialDelay:  time.Second,
	MaxDelay:      60 * time.Second,
	BackoffFactor: 2.0,
	Jitter:        1.0,
	ShouldRetry:   defaultShouldRetry,
}

func defaultShouldRetry(err error) bool {
	// A retry cannot fix an exhausted model-call budget: within this run
	// the counter only grows, so every retry would fail the same way.
	// Nested agenttool runs carry their own budget and counter, so a
	// retry inside such a run is governed by that run's budget.
	return !errors.Is(err, ErrInputValidation) && !errors.Is(err, agent.ErrLLMCallsLimitExceeded)
}

// DefaultRetryConfig returns a copy of the default retry policy
// (5 attempts, 1s initial delay, 60s cap, 2x backoff, full jitter).
// Every error is retried except ErrInputValidation, which a retry
// cannot fix because the input is deterministic, and
// agent.ErrLLMCallsLimitExceeded, which a retry cannot fix because
// this run's model-call budget is already exhausted (nested agenttool
// runs have their own budget). Override
// fields on the returned value to customize:
//
//	rc := workflow.DefaultRetryConfig()
//	rc.MaxAttempts = 10
//	cfg := workflow.NodeConfig{RetryConfig: rc}
func DefaultRetryConfig() *RetryConfig {
	return new(defaultRetryConfig)
}

// NodeConfig defines the configuration for a node.
//
// All fields are optional. The pointer-typed fields (RerunOnResume,
// WaitForOutput) are tri-state so node implementations can
// distinguish "user explicitly opted out" (&false) from "user did
// not configure" (nil).
type NodeConfig struct {
	// ParallelWorker, when true, runs the node concurrently for each
	// item of a list-typed input. The engine collects per-item
	// outputs and emits a single aggregate output event.
	ParallelWorker bool

	// RerunOnResume controls human-in-the-loop resume behavior:
	// &true re-runs the interrupted node from scratch on resume
	// (re-entry mode), &false routes the resume payload to the
	// node's successor as input (handoff mode), and nil defers to
	// the engine. The engine currently treats nil as handoff.
	RerunOnResume *bool

	// WaitForOutput, when true, parks the parent (ErrNodeInterrupted) to
	// re-run instead of completing it when a child dispatched via RunNode
	// finishes without setting an event Output — letting a multi-turn
	// child be retried rather than falsely completed with the zero value.
	// Only honored on the RunNode (dynamic sub-scheduler) path today. nil
	// means "use the engine default" — false for most node kinds.
	WaitForOutput *bool

	// RetryConfig, when non-nil, makes the scheduler retry this node
	// on failure per the policy. nil means "no retries".
	RetryConfig *RetryConfig

	// Timeout, when > 0, bounds a single activation of the node via
	// context.WithTimeout on the per-node context. Zero (the default)
	// means the node is bounded only by the parent invocation
	// context's deadline, if any.
	Timeout time.Duration

	// EmitsOwnSpan, when true, tells the scheduler not to wrap the node
	// in an "invoke_node" telemetry span because the node body already
	// starts its own span (e.g. an LlmAgent node whose wrapped agent
	// emits "invoke_agent"). This keeps the span tree consistent with
	// the direct agent path and adk-python.
	EmitsOwnSpan bool
}

// RetryConfig defines the parameters for retrying a failed node.
//
// Recommended construction is via DefaultRetryConfig and override
// the fields you want to customize:
//
//	rc := workflow.DefaultRetryConfig()
//	rc.MaxAttempts = 10
//	cfg := workflow.NodeConfig{RetryConfig: rc}
//
// Constructing via struct literal (RetryConfig{...}) is permitted
// but discouraged: any unset field defaults to its zero value, not
// to DefaultRetryConfig's value. The zero RetryConfig is a valid
// "no retry, no backoff, no jitter" policy.
//
// The struct shape is deliberately a flat set of plain values: no
// dependency on cenkalti/backoff/v5.
type RetryConfig struct {
	// Maximum number of attempts, including the original request. If 0 or 1, it means no retries. If not specified, default to 5.
	MaxAttempts int

	// Initial delay before the first retry, in fractions of a second. If not specified, default to 1 second.
	InitialDelay time.Duration

	// Maximum delay between retries, including jitter. If not specified, default to 60 seconds.
	MaxDelay time.Duration

	// BackoffFactor is the per-attempt multiplier applied to the
	// delay. A factor of 1.0 means a constant InitialDelay between
	// retries; 2.0 means classic exponential backoff. Values < 1.0
	// shrink the delay each attempt (rare but permitted).
	BackoffFactor float64

	// Jitter is a randomness factor in [0.0, 1.0]. The actual delay
	// is sampled from delay * (1 ± Jitter). A positive MaxDelay caps the base
	// delay at MaxDelay / (1 + Jitter) before sampling. Zero jitter means deterministic
	// delays.
	Jitter float64

	// Predicate that defines when to retry (true means retry). If not specified, default to true.
	ShouldRetry func(error) bool
}
