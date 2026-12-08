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

package runconfig

import (
	"context"
	"sync"
	"sync/atomic"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
)

type StreamingMode string

const (
	StreamingModeNone StreamingMode = "none"
	StreamingModeSSE  StreamingMode = "sse"
	StreamingModeBidi StreamingMode = "bidi"
)

// RunConfig carries the per-invocation runtime settings that the flow needs but
// that are not part of any single agent's configuration. It is stored on the Go
// context by the runner and must be used by pointer: it holds the invocation's
// model-call counter.
type RunConfig struct {
	StreamingMode StreamingMode
	Live          *agent.LiveRunConfig

	// LiveRequestQueue is the caller-supplied queue attached via
	// runner.WithLiveRequestQueue or agent.WithLiveRequestQueue. Flow.RunLive
	// drains it directly.
	LiveRequestQueue *agent.LiveRequestQueue

	// RunnerQueueLocked reports whether the runner installed an explicit
	// caller-supplied LiveRequestQueue via runner.WithLiveRequestQueue, which
	// takes precedence over context-attached queues.
	RunnerQueueLocked bool

	// RunnerManagedLive reports whether this RunConfig belongs to a Runner.RunLive
	// invocation, so Flow.RunLive skips direct in-memory session updates even when
	// sub-agents override or clear LiveRequestQueue.
	RunnerManagedLive bool

	// OnLiveRequestRead validates, normalizes, and records a request dequeued
	// directly from LiveRequestQueue by Flow.RunLive.
	OnLiveRequestRead func(*agent.LiveRequest) error

	// OnLiveRequestSend records a request accepted via LiveSession.Send inside
	// Flow.RunLive before sending it to the live connection when requests are not
	// buffered in a queue.
	OnLiveRequestSend func(agent.LiveRequest) error

	// WaitLiveTransferPersist, when set, blocks until the event with eventID,
	// the function response event of a live transfer, has been handled by the
	// runner: persisted, or skipped as an event the runner does not persist.
	// It reports whether the target may start: false when persisting failed,
	// when ctx ended, or when the runner stopped consuming events first.
	// Runner.RunLive sets it; Flow.RunLive calls it before it starts the
	// transfer target, so that the target sees the response in the session.
	WaitLiveTransferPersist func(ctx context.Context, eventID string) bool

	// MaxLLMCalls is the resolved model-call budget for this invocation. See
	// ResolveMaxLLMCalls. Non-positive means no limit.
	MaxLLMCalls int

	// HTTPOptions is the invocation's agent.RunConfig.HTTPOptions. The flow
	// reads it from the invocation context; it is kept here for
	// tool/agenttool, whose tool context has no run config, to forward to the
	// nested run.
	HTTPOptions *genai.HTTPOptions

	// Labels is the invocation's agent.RunConfig.Labels, kept here for
	// tool/agenttool to forward to the nested run, as HTTPOptions is.
	Labels *map[string]string

	// llmCalls counts model calls made during this invocation, across every
	// agent it runs, so one budget covers the whole invocation rather than one
	// budget per agent.
	llmCalls atomic.Int64

	// unreadLive retains a LiveRequest dequeued from LiveRequestQueue when a
	// connection or sub-agent stopped before consuming it. RunConfigs reading
	// the same queue share one buffer; ensureUnread allocates it on first use.
	unreadLive atomic.Pointer[unreadLiveRequests]

	// parent points to the root RunConfig of the invocation when this RunConfig
	// was derived via WithLiveRequestQueue or ForNewLiveSession, sharing llmCalls
	// without copying atomics.
	parent *RunConfig
}

type unreadLiveRequests struct {
	mu    sync.Mutex
	items []agent.LiveRequest
}

// PushUnreadLiveRequest prepends req to the retained unread live requests so
// the next connection or sub-agent consumes it before reading from
// LiveRequestQueue.
func (c *RunConfig) PushUnreadLiveRequest(req agent.LiveRequest) {
	if c == nil {
		return
	}
	u := c.ensureUnread()
	u.mu.Lock()
	defer u.mu.Unlock()
	u.items = append([]agent.LiveRequest{req}, u.items...)
}

// PopUnreadLiveRequest removes and returns a retained unread live request, and
// false when none is retained.
func (c *RunConfig) PopUnreadLiveRequest() (agent.LiveRequest, bool) {
	if c == nil {
		return agent.LiveRequest{}, false
	}
	u := c.ensureUnread()
	u.mu.Lock()
	defer u.mu.Unlock()
	if len(u.items) == 0 {
		return agent.LiveRequest{}, false
	}
	req := u.items[0]
	u.items = u.items[1:]
	return req, true
}

func (c *RunConfig) ensureUnread() *unreadLiveRequests {
	if u := c.unreadLive.Load(); u != nil {
		return u
	}
	c.unreadLive.CompareAndSwap(nil, &unreadLiveRequests{})
	return c.unreadLive.Load()
}

func (c *RunConfig) root() *RunConfig {
	if c != nil && c.parent != nil {
		return c.parent
	}
	return c
}

func (c *RunConfig) hasConfigBesidesQueue() bool {
	return c != nil && (c.Live != nil ||
		c.RunnerQueueLocked ||
		c.RunnerManagedLive ||
		c.OnLiveRequestRead != nil ||
		c.OnLiveRequestSend != nil ||
		c.WaitLiveTransferPersist != nil ||
		c.MaxLLMCalls != 0 ||
		c.HTTPOptions != nil ||
		c.Labels != nil)
}

// WithLiveRequestQueue returns a bidirectional RunConfig carrying q while
// preserving invocation-wide configuration and delegating shared invocation
// state (llmCalls) to the root RunConfig. The result shares c's unread-request
// buffer when q is c's own non-nil queue, and has its own otherwise. It returns
// nil when q is nil and c is nil or holds no settings besides LiveRequestQueue.
func (c *RunConfig) WithLiveRequestQueue(q *agent.LiveRequestQueue) *RunConfig {
	if c == nil {
		if q == nil {
			return nil
		}
		return &RunConfig{
			StreamingMode:    StreamingModeBidi,
			LiveRequestQueue: q,
		}
	}
	if q == nil && !c.hasConfigBesidesQueue() {
		return nil
	}
	out := &RunConfig{
		StreamingMode:           StreamingModeBidi,
		Live:                    c.Live,
		LiveRequestQueue:        q,
		RunnerQueueLocked:       c.RunnerQueueLocked,
		RunnerManagedLive:       c.RunnerManagedLive,
		OnLiveRequestRead:       c.OnLiveRequestRead,
		OnLiveRequestSend:       c.OnLiveRequestSend,
		WaitLiveTransferPersist: c.WaitLiveTransferPersist,
		MaxLLMCalls:             c.MaxLLMCalls,
		HTTPOptions:             c.HTTPOptions,
		Labels:                  c.Labels,
		parent:                  c.root(),
	}
	if q != nil && q == c.LiveRequestQueue {
		out.unreadLive.Store(c.ensureUnread())
	}
	return out
}

// ForNewLiveSession returns the RunConfig for a new live session of the same
// invocation, such as the target of a live transfer, that connects with live.
// It keeps c's queue, its unread-request buffer, its recording hooks and its
// invocation-wide settings, and shares llmCalls with c's root, leaving c
// unmodified. A nil c yields a RunConfig carrying only live.
func (c *RunConfig) ForNewLiveSession(live *agent.LiveRunConfig) *RunConfig {
	if c == nil {
		return &RunConfig{StreamingMode: StreamingModeBidi, Live: live}
	}
	out := &RunConfig{
		StreamingMode:           StreamingModeBidi,
		Live:                    live,
		LiveRequestQueue:        c.LiveRequestQueue,
		RunnerQueueLocked:       c.RunnerQueueLocked,
		RunnerManagedLive:       c.RunnerManagedLive,
		OnLiveRequestRead:       c.OnLiveRequestRead,
		OnLiveRequestSend:       c.OnLiveRequestSend,
		WaitLiveTransferPersist: c.WaitLiveTransferPersist,
		MaxLLMCalls:             c.MaxLLMCalls,
		HTTPOptions:             c.HTTPOptions,
		Labels:                  c.Labels,
		parent:                  c.root(),
	}
	out.unreadLive.Store(c.ensureUnread())
	return out
}

func ToContext(ctx context.Context, cfg *RunConfig) context.Context {
	// TODO(kdroste): move to invocationContext?
	return context.WithValue(ctx, runConfigCtxKey, cfg)
}

func FromContext(ctx context.Context) *RunConfig {
	m, ok := ctx.Value(runConfigCtxKey).(*RunConfig)
	if !ok {
		return nil
	}
	return m
}

type ctxKey int

const runConfigCtxKey ctxKey = 0
